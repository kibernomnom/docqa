import asyncpg

from app.config import Settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename    TEXT NOT NULL,
    content     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    attempts    INT NOT NULL DEFAULT 0,
    error       TEXT,
    locked_at   TIMESTAMPTZ,
    run_after   TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position    INT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);
CREATE INDEX IF NOT EXISTS documents_queue_idx
    ON documents (run_after) WHERE status IN ('pending', 'processing');
"""


def to_vector(values: list[float]) -> str:
    """Render a list of floats as a pgvector literal."""
    return "[" + ",".join(map(repr, values)) + "]"


async def init_schema(settings: Settings) -> None:
    conn = await asyncpg.connect(settings.database_url, timeout=10)
    try:
        async with conn.transaction():
            # API and worker start together: serialize the DDL.
            await conn.execute("SELECT pg_advisory_xact_lock(727274)")
            await conn.execute(SCHEMA.format(dim=settings.embed_dim))
    finally:
        await conn.close()


async def create_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        settings.database_url, min_size=1, max_size=10, timeout=10, command_timeout=30
    )
