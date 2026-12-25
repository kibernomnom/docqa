# docqa

Ask questions about your documents and get answers with sources.
FastAPI, PostgreSQL + pgvector, and any OpenAI-compatible model server (llama.cpp, or a hosted API).

## Architecture

```
upload -> API -> documents (status=pending)
                      |  FOR UPDATE SKIP LOCKED
                   worker -> embeddings -> chunks (pgvector, HNSW)
ask    -> API -> nearest chunks -> LLM -> answer + sources
```

- PostgreSQL doubles as the job queue, so no Redis or Celery is needed.
- Failed jobs retry with exponential backoff; jobs from a crashed worker are reclaimed.
- Timeouts on database and model calls, upload limits, API key auth.

## Run

Start the model servers (example with llama.cpp):

```bash
llama-server -m chat-model.gguf --port 8080 --host 0.0.0.0
llama-server -m nomic-embed-text-v1.5.Q8_0.gguf --embeddings --port 8081 --host 0.0.0.0
```

`--host 0.0.0.0` lets the containers reach the servers; keep these ports firewalled.

```bash
cp .env.example .env    # set API_KEY and POSTGRES_PASSWORD
docker compose up --build -d
```

## Use

```bash
export API_KEY=...   # same value as in .env
curl -H "X-API-Key: $API_KEY" -F "file=@handbook.pdf" localhost:8000/documents
curl -H "X-API-Key: $API_KEY" localhost:8000/documents
curl -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
     -d '{"question": "What is the refund period?"}' localhost:8000/ask
```

Interactive docs: http://localhost:8000/docs

## Test

Needs PostgreSQL with pgvector. Model calls are mocked. The test database is wiped on each run.

```bash
pip install -r requirements-dev.txt
TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/docqa_test pytest
```

## Limitations

- Single tenant: one API key sees all documents.
- Changing `EMBED_DIM` or the embedding model requires re-creating the `chunks` table.
- Put a reverse proxy with a request size limit in front before exposing it.
- Scanned PDFs are not supported (no OCR).
