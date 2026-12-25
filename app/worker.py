"""Indexing worker. PostgreSQL is the queue (FOR UPDATE SKIP LOCKED)."""

import asyncio
import logging
import signal

import asyncpg

from app.config import Settings, get_settings
from app.db import create_pool, init_schema, to_vector
from app.llm import LLMClient
from app.text import split_text

log = logging.getLogger("docqa.worker")
BATCH = 16


async def claim(pool: asyncpg.Pool, settings: Settings) -> asyncpg.Record | None:
    # Jobs left in 'processing' by a crashed worker are picked up again once stale.
    await pool.execute(
        """UPDATE documents SET status = 'failed', error = 'worker stopped during indexing'
           WHERE status = 'processing' AND attempts >= $1
             AND locked_at < now() - make_interval(secs => $2)""",
        settings.job_max_attempts,
        settings.job_stale_seconds,
    )
    return await pool.fetchrow(
        """UPDATE documents SET status = 'processing', locked_at = now(),
               attempts = attempts + 1
           WHERE id = (
               SELECT id FROM documents
               WHERE (status = 'pending' AND run_after <= now())
                  OR (status = 'processing'
                      AND locked_at < now() - make_interval(secs => $1))
               ORDER BY run_after FOR UPDATE SKIP LOCKED LIMIT 1
           )
           RETURNING id, content, attempts""",
        settings.job_stale_seconds,
    )


async def index_document(
    pool: asyncpg.Pool, llm: LLMClient, settings: Settings, job: asyncpg.Record
) -> None:
    chunks = split_text(job["content"], settings.chunk_size, settings.chunk_overlap)
    vectors: list[list[float]] = []
    for i in range(0, len(chunks), BATCH):
        vectors += await llm.embed(chunks[i : i + BATCH])
        # Heartbeat: a long document must not look abandoned.
        await pool.execute("UPDATE documents SET locked_at = now() WHERE id = $1", job["id"])

    async with pool.acquire() as conn, conn.transaction():
        # The attempt number guards against a stale worker or a deleted document.
        owned = await conn.fetchval(
            "SELECT 1 FROM documents WHERE id = $1 AND attempts = $2 FOR UPDATE",
            job["id"],
            job["attempts"],
        )
        if not owned:
            return
        await conn.execute("DELETE FROM chunks WHERE document_id = $1", job["id"])
        await conn.executemany(
            """INSERT INTO chunks (document_id, position, content, embedding)
               VALUES ($1, $2, $3, $4::text::vector)""",
            [(job["id"], n, c, to_vector(v)) for n, (c, v) in enumerate(zip(chunks, vectors))],
        )
        await conn.execute(
            "UPDATE documents SET status = 'ready', error = NULL WHERE id = $1", job["id"]
        )


async def run_once(pool: asyncpg.Pool, llm: LLMClient, settings: Settings) -> bool:
    """Process one job. Returns False when the queue is empty."""
    job = await claim(pool, settings)
    if job is None:
        return False
    try:
        await index_document(pool, llm, settings, job)
        log.info("indexed document %s", job["id"])
    except Exception as exc:
        log.exception("indexing document %s failed", job["id"])
        final = job["attempts"] >= settings.job_max_attempts
        await pool.execute(
            """UPDATE documents SET status = $3, error = $4,
                   run_after = now() + make_interval(secs => $5)
               WHERE id = $1 AND attempts = $2""",
            job["id"],
            job["attempts"],
            "failed" if final else "pending",
            str(exc)[:500],
            10 * 2 ** job["attempts"],
        )
    return True


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    await init_schema(settings)
    pool = await create_pool(settings)
    llm = LLMClient(settings)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        while not stop.is_set():
            try:
                busy = await run_once(pool, llm, settings)
            except (asyncpg.PostgresError, OSError, TimeoutError):
                log.exception("database error")
                busy = False
            if not busy:
                try:
                    await asyncio.wait_for(stop.wait(), settings.worker_poll_seconds)
                except TimeoutError:
                    pass
    finally:
        await llm.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
