# Nexora Knowledge Desk

A FastAPI document assistant with user-isolated temporary uploads and an optional real OpenAI model pipeline. The public sample knowledge base contains five original fictional business documents.

Live demo: https://nexora-knowledge-desk.onrender.com

## Interactive RAG execution inspector

The browser connects to `POST /api/ask/stream` and renders real NDJSON events emitted immediately before and after each measured stage:

1. Input guardrails (length, obvious credential patterns and unexpected controls).
2. Document scope and ownership checks.
3. Open/rebuild the selected document embedding index. The local preview reuses existing vectors; live BYOK re-embeds only the selected chunks with OpenAI into request-local memory.
4. Query embedding, including the actual model, vector dimension and norm.
5. Cosine-vector retrieval, including the ranked candidates and their similarity scores.
6. Evidence filtering (score threshold, offline lexical overlap and top-K), with a decision for each candidate.
7. Context assembly, passage IDs and the actual character count.
8. Structured cited answer blocks in live mode or extractive response in preview.
9. Evidence review: a second live model call reviews only initially cited excerpts for relevance, support and concise wording, and supplies exact supporting quotes. The server checks claim IDs, citation subsets and quote presence; invalid evidence is withheld. Skipped for offline previews and abstentions.
10. Citation validation: every answer block must reference an available passage, then the server renders numbered markers. A valid evidence abstention returns no claims and passes validation without requiring citations.
11. Final response and aggregate usage.

Each stage exposes measured duration, elapsed time, status and structured metadata. Provider call timing and token usage are counted from actual provider responses, not estimated. The event log distinguishes completed, blocked, skipped and failed stages; unrun stages are not reported as completed. The inspector exposes no model chain-of-thought, raw prompts or credentials. The source cards default to cited passages and show matching supporting quotes; All retrieved exposes unused candidates separately. Users can re-open one of the last five query traces in the current page.

The separate **Document index** tab shows the actual parse, chunking, local embedding and private vector upsert measurements returned at the end of an upload. Duplicate documents reuse existing vectors and visibly skip embedding and index writes. Sample data was indexed at service startup; no pretend ingestion trace is generated for it.

These are observable stages in a small sequential RAG pipeline, not a fabricated LangGraph workflow or a production distributed tracing system.

## Adaptive retrieval and document-level questions

Choose **Auto (recommended)**, **Focused vector search** or **Document overview** in the question form.

- **Auto** routes summary, overall experience, work history and similar broad questions to document-context retrieval. A small, selected private corpus that fits the bounded context also uses this route for live questions. It reads the selected indexed text directly, including sections with low semantic similarity, and makes only one generation request. It does not create or fake query/document embeddings.
- **Focused vector search** uses ranked cosine candidates, relevance thresholds and top-K. If the live retrieval threshold excludes every candidate, the best ranked candidates are sent to the grounded model for an answer or explicit abstention; low similarity is not an answerability verdict. Offline focused retrieval still abstains when no sufficiently relevant passages match.
- **Document overview** explicitly selects the context-coverage route. Coverage is measured over selected *indexed* passages; up to 36 passages and a bounded 36,000-byte source-context allocation are included, balanced across documents. Larger scopes report partial coverage rather than pretending to read all documents. The offline overview displays cited extractive excerpts, not an AI-written summary.
- A newly uploaded private file becomes the sole selected source by default. Users can include additional documents manually. On reload, existing private documents are selected instead of sample documents when available. The scope is still verified server-side before any provider call.
- The inspector displays the actual route reason, included/omitted chunks, per-document coverage, and skipped embedding stages. No similarity scores are fabricated for direct document context. The model is asked to synthesize across relevant excerpts and, for duration questions, account for date ranges and overlapping roles without inventing missing dates. Citation validation remains structural, not a guarantee of correct dates or arithmetic.

## Live AI mode

- Focused live search uses OpenAI text-embedding-3-small semantic embeddings for selected sample/private document chunks and queries; live indexing is batched and rebuilt in request-local memory. Auto document context and explicit document overview bypass embedding calls. Uploads initially use only local hashed vectors, so they require no key. Cosine retrieval is performed in memory on free Render.
- OpenAI gpt-4o-mini generates structured answer blocks, each with its explicitly declared citation numbers constrained by a schema enum of the retrieved sources. The server validates all block references and renders clickable numbered markers; no duplicate inline citation text is required from the model. Invalid, contradictory or absent references on answered claims fail visibly. A valid insufficient-evidence response contains no claims. The review can remove redundant citations and unrelated claim blocks, while retaining multiple necessary references for calculations. A model judgment and matching quote are not proof of factual entailment or accuracy.
- Upload PDF, DOCX, Markdown or plain UTF-8 text, see extracted chunks, select documents, ask new questions, inspect clickable source excerpts and per-query token/latency metrics. Uploaded text is scoped by an unguessable HttpOnly session cookie and never added to the shared seed index.
- By default, no-key mode is explicitly labeled offline preview. It supports the same upload isolation using lexical hashed vectors and extractive answers, not learned semantic embeddings or generative AI.
- The original PostgreSQL/pgvector storage adapter remains available for the shared seed index in a local configuration. Public Render always uses in-memory storage and does not provision a paid database.

## Setup

Python 3.12:

```bash
python -m venv .venv
# activate .venv (Windows: .venv\\Scripts\\Activate.ps1)
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000. Choose **Use my OpenAI API key** in the browser, enter your own OpenAI API project key and confirm the disclosure for each question. No key is required for the default offline preview or uploads. An answered live query incurs one additional chat completion for evidence review (charged to the supplied project); abstention skips review, and no billed call is automatically retried. For optional self-hosted API-only configuration, set OPENAI_API_KEY and NEXORA_MODE=auto in .env and explicitly request hosted mode. OPENAI_MODEL and OPENAI_EMBEDDING_MODEL are configurable; use a chat model that supports structured outputs and an embedding model that supports a 1536-dimensional vector. The service does not silently fall back if its configured model provider fails. For local persistence of the seed corpus, set VECTOR_STORE=pgvector and DATABASE_URL and install the full requirements. Private uploads always remain in memory.

Render: Free Python web service, build `pip install -r requirements-demo.txt`, start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, health check /api/health. The existing requirements-demo.txt has all dependencies needed for OpenAI HTTP calls and document parsing. No OPENAI_API_KEY environment variable is needed for public BYOK. API billing is separate from hosting.

## Try it

1. Ask "What is the P1 support response target?" in offline mode. Inspect Vector retrieval, Evidence filter, Citation validation and the source citation.
2. Create a non-confidential TXT file containing a fictional rule and upload it. Inspect all four measured Document index stages. Select that document only and ask a question about the rule. Try another browser session: the uploaded document must not appear there.
3. Clear your private uploads. Ask 'What is Nexora’s office parking fee?' to see the evidence filter block the generation and citation stages.
4. Optionally select BYOK and use a restricted disposable API project key; compare the 1536-dimensional semantic embeddings and actual provider usage to the no-key lexical mode.

API: GET /api/health, GET /api/documents, POST /api/documents with filename, content_base64, consent (legacy field, upload is always local); POST /api/ask and POST /api/ask/stream with question, top_k (1–6), doc_ids, strategy (auto/focused/overview; default auto), and consent (true for live questions); DELETE /api/documents/session clears this browser's private documents.

The JSON ask endpoint returns the result and a complete trace. The streaming endpoint emits `type:stage` records with stage, status, detail, elapsed_ms, duration_ms and metadata, then a `type:result` record with the same final data. `type:heartbeat` keeps long requests active; `type:error` carries a sanitized status and message after streaming has begun. Initial validation errors use normal HTTP error codes. Upload responses include a measured ingestion trace.

## BYOK privacy

- Enter an OpenAI API project key for each live question. The masked input clears at submission. The app sends the key through the HTTPS Authorization header, uses it only for that request's OpenAI embedding and generation calls, and resets the request-scoped credential on completion or failure.
- No visitor key is persisted in browser storage, cookies, session memory, databases, files, source, environment variables, or application logs. The key is never inserted into documents, model prompts, results or traces. Errors are sanitized, responses are no-store, and provider calls use a fixed HTTPS endpoint without redirects.
- Uploads always use local indexing; no credential is sent on upload. Live questions require explicit consent to send selected document text to OpenAI for embeddings when focused search is used, or selected indexed text for direct document context, plus the question and evidence for generation. Live vectors are request-local and are not retained. Uploaded documents remain available in the separate offline index until cleared/expired.
- API callers send `X-Nexora-Mode: byok` and `Authorization: Bearer <your-key>` with an ask request and `consent:true`. For offline questions, send `X-Nexora-Mode: preview` without the Authorization header. Provider failures do not silently fall back.
- The server and OpenAI necessarily handle the key transiently; this is not a guarantee of zero memory retention, browser-extension behavior, infrastructure logging or provider retention. Use a dedicated restricted/revocable project key and monitor spend. Never upload confidential material.

## Safety and limits

PDF / DOCX / TXT / MD, maximum 2 MiB per upload, 20 PDF pages, 30,000 extracted characters, 32 chunks and 3 documents per session. PDF/DOCX are parsed in a separate process with a timeout/resource bounds; no file paths or executable content accepted. Private session state expires 30 minutes after the most recent upload and may be evicted earlier due to capacity (12 concurrent stored sessions) or an instance restart. No persistence or shared indexing of visitor data. Model input includes retrieved passages and questions; when live mode is enabled, document text is sent to OpenAI for embedding. Only upload fictional, non-sensitive data; no confidential or personal information. Session isolation is not authentication or production-grade security.

Eight requests/minute per observed peer, 25/minute process-wide, two concurrent requests. MAX_PROVIDER_CALLS_24H defaults to 80 attempted calls per process per rolling 24 hours across embedding and chat requests, with 800 maximum completion tokens per chat request. This is best-effort: reset on service restart, no hard monetary cap. Configure project budget alerts and monitor provider costs. Render Free sleeps and restarts; no always-on guarantee.

## Tests

```bash
python -m unittest discover -s tests -v
```

Unit tests exercise ingestion, citations, DOCX/PDF parsing, unknown queries, scope, session isolation, streamed stage order, candidate decisions, measured timings, duplicate uploads, skipped stages, guardrail rejection and invalid citation suppression. Concurrent stream tests verify individual request credentials at the mocked provider transport boundary. Adaptive retrieval regressions verify the entire selected fictional résumé reaches the mocked generation request, excludes unselected text, uses two chat calls and no embeddings for a successful overview answer, rejects cross-session scope, reports partial coverage, and allows the model to abstain after a low-score focused retrieval. Citation regressions cover missing inline markers, multiple references, conflicting references, multiple claim blocks, explicit abstention and unsafe output. Review regressions check irrelevant-claim pruning, minimal citation subsets, cross-claim references, fabricated quotations, malformed reviews and provider failures. Mocked-provider tests exercise actual semantic-embedding and generation request contracts without spending API credits. Live API verification requires a real key. No production accuracy or financial performance is claimed.
