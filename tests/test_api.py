import httpx

from app.llm import LLMClient
from app.text import split_text
from app.worker import run_once


async def upload(client, name="notes.txt", body=b"Refunds are processed within 14 days."):
    return await client.post("/documents", files={"file": (name, body)})


async def test_upload_index_ask(client, app, llm, settings):
    response = await upload(client)
    assert response.status_code == 202
    assert response.json()["status"] == "pending"

    assert await run_once(app.state.pool, llm, settings)
    assert (await client.get("/documents")).json()[0]["status"] == "ready"

    answer = (await client.post("/ask", json={"question": "When are refunds paid?"})).json()
    assert answer["answer"] == "Answer [1]"
    assert answer["sources"][0]["filename"] == "notes.txt"


async def test_requires_api_key(client):
    response = await client.get("/documents", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


async def test_rejects_bad_files(client, settings):
    assert (await upload(client, "a.exe")).status_code == 422
    assert (await upload(client, body=b"\xff\xfe\xfa")).status_code == 422
    assert (await upload(client, "a.pdf", b"not a pdf")).status_code == 422
    big = b"a" * (settings.max_upload_bytes + 1)
    assert (await upload(client, body=big)).status_code == 413


async def test_delete(client):
    document_id = (await upload(client)).json()["id"]
    assert (await client.delete(f"/documents/{document_id}")).status_code == 204
    assert (await client.delete(f"/documents/{document_id}")).status_code == 404


async def test_failed_job_is_retried_then_marked_failed(client, app, settings):
    broken = LLMClient(settings, transport=httpx.MockTransport(lambda _: httpx.Response(400)))
    await upload(client)
    for _ in range(settings.job_max_attempts):
        await app.state.pool.execute("UPDATE documents SET run_after = now()")
        assert await run_once(app.state.pool, broken, settings)
    await broken.close()
    document = (await client.get("/documents")).json()[0]
    assert document["status"] == "failed"
    assert document["error"]


def test_split_text_covers_input():
    words = [f"w{i}" for i in range(500)]
    chunks = split_text(" ".join(words), size=200, overlap=50)
    assert all(len(c) <= 200 for c in chunks)
    assert set(words) <= set(" ".join(chunks).split())
