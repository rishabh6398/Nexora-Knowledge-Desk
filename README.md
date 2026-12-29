# Nexora Knowledge Desk — document RAG assistant

Original portfolio demo by Hrishabh Dubey. Search a fictional consulting firm's policy, agreement, service catalog and engagement documents using a browser UI or REST API.

## Features

- Five synthetic Markdown documents pre-indexed on startup.
- PDF/text/Markdown upload, page-aware extraction, section-aware chunking with overlap, deduplication by content-derived ID.
- Two embedding backends: deterministic hashed word/bigram vectors (offline lexical baseline, **not** neural semantic embeddings) or optional OpenAI embeddings.
- Two stores: in-memory exact cosine search (default) or a real PostgreSQL/pgvector adapter with persisted vectors and SQL cosine-distance queries.
- Query/document filters, ranked source excerpts, source numbering, similarity scores, and insufficient-evidence handling.
- Extractive no-key answers from the best passage, or optional LLM generation with citation checking.

## Setup (Python 3.11/3.12 recommended)

From this project folder:

**Windows PowerShell**
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

If activation is blocked, use `.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt` then `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8002`.

**macOS/Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Open http://localhost:8002 and http://localhost:8002/docs. No API key or database required for offline demo mode.

### Enable PostgreSQL / pgvector

Install Docker Desktop or Docker Engine with Compose. Stop the demo server first, then:
```bash
python -m pip install -r requirements.txt
docker compose up -d
docker compose ps
```
Copy `.env.example` to `.env` and set:
```
VECTOR_STORE=pgvector
DATABASE_URL=postgresql://nexora:demo_password@localhost:5433/nexora
EMBEDDING_MODE=local
ANSWER_MODE=local
```
Wait for the database container to become healthy, then start uvicorn again. PostgreSQL auto-creates the vector extension and a dimension-specific table. The `demo_password` is a local development example only. The database is bound to localhost. To stop the database: `docker compose down`. The named volume preserves indexed documents; `docker compose down -v` removes that volume and its data.

### Enable semantic embeddings and LLM answers

Install full requirements, copy `.env.example` into `.env`, and set:
```
OPENAI_API_KEY=your-own-key
EMBEDDING_MODE=openai
ANSWER_MODE=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_MODEL=gpt-4o-mini
```
Either memory or pgvector store can be used. Use models supported by your account (embedding model must support 1536 output dimensions). Restart after changing settings. The sample documents are indexed into the appropriate embedding namespace; uploads indexed under a different model must be re-uploaded. API usage costs money. Only the offline mode was tested here. Do not send confidential documents to an external provider.

## Demo walkthrough

Ask **What is the P1 support response target?** → the BluePeak agreement excerpt states 4 business hours.
Ask **How much annual leave do employees receive?** → 18 business days per calendar year.
Ask **What is Nexora's office parking fee?** → no supporting evidence.
Try deselecting the employee handbook and asking about annual leave; the search scope changes. Upload an original UTF-8 .txt, .md or text-based .pdf file (5 MB max; PDFs up to 75 pages), then query it. A ready-to-upload fictional PDF is included at `data/upload_samples/equipment_allowance.pdf`; ask “What is the annual equipment reimbursement?” after uploading it.

These are examples using fictional policy values, not real advice or real company records.

## Architecture

```mermaid
flowchart LR
  A[PDF / MD / TXT] --> B[Parse & chunk]
  B --> C[Embed passages]
  C --> D[(Memory or pgvector)]
  E[Question + document filter] --> F[Embed question]
  F --> D
  D --> G[Rank and threshold passages]
  G --> H[Extract or generate answer]
  H --> I[Answer + source references]
```

## API

```bash
curl -X POST http://localhost:8002/api/ask -H "Content-Type: application/json" -d '{"question":"What is the P1 support response target?","top_k":4}'
```

- GET /api/documents: document IDs and indexed chunk counts.
- POST /api/documents: JSON with filename and content_base64 for the file bytes.
- POST /api/ask: question, top_k (1–8), optional doc_ids list.
- GET /api/health: actual embedding model, store and answer mode.

The answer history is displayed in the browser; each question retrieves independently (no conversational query rewriting).

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
```
Exercises seeded indexing, deduplication, expected source and answer, an unknown question, document filtering, upload validation, blank PDF rejection, embeddings and API. Scores are cosine similarity heuristics and not calibrated confidence. The optional PostgreSQL and OpenAI modes require Docker/service credentials and are not tested by the included offline suite.

## Project structure

- app/rag.py: parsing, chunking, embeddings, memory and pgvector stores, answer pipeline.
- app/main.py: HTTP API and document seeding.
- data/: fictional policies, contracts and engagement examples.
- web/: responsive UI, no frontend build tooling.
- tests/: automated offline suite.
- compose.yaml: local pgvector database.
- PORTFOLIO.md: Upwork case-study copy.

## Limitations / production hardening

Local demonstration only; no authentication or multi-tenant separation. Do not expose publicly without user isolation, upload security, resource limits, document deletion/retention controls and rate limiting. The in-memory store is transient. Exact vector search suits the tiny dataset; add indexes and reranking for scale. The offline embedder is lexical and can miss synonyms or falsely match text; retrieval threshold is illustrative. PDF extraction has no OCR. Citation validation ensures IDs exist, not that every generated claim is entailed by the excerpt. Add a labeled evaluation set with retrieval and answer metrics before real deployment.
