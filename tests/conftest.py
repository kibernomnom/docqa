import json
import os

import httpx
import pytest
from asgi_lifespan import LifespanManager

from app.config import Settings
from app.llm import LLMClient
from app.main import create_app

KEY = "test-key-0123456789"
DIM = 8


def fake_model(request: httpx.Request) -> httpx.Response:
    """Deterministic stand-in for the model server."""
    body = json.loads(request.content)
    if request.url.path.endswith("/embeddings"):
        data = [
            {"index": i, "embedding": [float(t.lower().count(c)) + 0.01 for c in "aeiorstn"]}
            for i, t in enumerate(body["input"])
        ]
        return httpx.Response(200, json={"data": data})
    return httpx.Response(200, json={"choices": [{"message": {"content": "Answer [1]"}}]})


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        api_key=KEY,
        embed_dim=DIM,
        database_url=os.getenv(
            "TEST_DATABASE_URL", "postgresql://docqa:docqa@localhost:5432/docqa_test"
        ),
    )


@pytest.fixture
async def llm(settings):
    client = LLMClient(settings, transport=httpx.MockTransport(fake_model))
    yield client
    await client.close()


@pytest.fixture
async def app(settings, llm):
    application = create_app(settings, llm)
    async with LifespanManager(application):
        await application.state.pool.execute("TRUNCATE documents CASCADE")
        yield application


@pytest.fixture
async def client(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"X-API-Key": KEY},
    ) as c:
        yield c
