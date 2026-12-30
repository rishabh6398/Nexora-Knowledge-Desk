from pathlib import Path
import os
import json
import queue
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Literal
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .rag import RagEngine, MemoryStore, CompositeStore
from .guard import Guard, BodyLimit
from . import llm
from .byok import resolve, SecurityHeaders
from .trace import Trace, TraceCancelled
from .retrieval import choose_strategy

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE=Path(__file__).parents[1]
STORE="memory" if os.getenv("RENDER","").lower()=="true" else os.getenv("VECTOR_STORE","memory")
# The immutable local index serves sample metadata and offline retrieval.
# Live requests re-embed only selected documents in request-local memory.
offline=RagEngine(embedding_mode="local",answer_mode="local")
offline.seed(BASE/"data")
preview_pg=None
init_lock=threading.Lock()
app=FastAPI(title="Nexora Knowledge Desk",version="4.0.0")
app.add_middleware(BodyLimit,limit=2_900_000)
app.add_middleware(SecurityHeaders)
@app.exception_handler(RequestValidationError)
async def validation_error(request,exc):
    # Avoid echoing raw invalid request fields or credentials.
    return JSONResponse(status_code=422,content={"detail":"Invalid request fields. Check the request and try again."})

app.mount("/assets",StaticFiles(directory=BASE/"web"),name="assets")
guard=Guard(per_minute=8,global_minute=25)
COOKIE="nexora_docs"
TTL=1800
MAX_SESSIONS=12
MAX_DOCS=3
MAX_CHUNKS=32
lock=threading.RLock()

@dataclass
class PrivateSession:
    expires: float
    store: MemoryStore

sessions:dict[str,PrivateSession]={}

def prune():
    now=time.monotonic()
    for k,v in list(sessions.items()):
        if v.expires<=now:sessions.pop(k,None)

def session(request):
    token=request.cookies.get(COOKIE,"")
    with lock:
        prune()
        return token,sessions.get(token)

def preview_engine():
    global preview_pg
    if STORE=="memory":return offline
    with init_lock:
        if preview_pg is None:
            candidate=RagEngine("local","local",store=STORE,database_url=os.getenv("DATABASE_URL"))
            candidate.seed(BASE/"data")
            preview_pg=candidate
        return preview_pg

def live_view(private,doc_ids):
    # Build only this request's selected embedding space, keyed by document ID
    # (not by visitor key). Neither credentials nor live vectors are cached.
    scoped={c.id:c for c in offline.store.snapshot(doc_ids)}
    if private:
        scoped.update({c.id:c for c in private.store.snapshot(doc_ids)})
    result=RagEngine("openai","openai")
    result.reembed(list(scoped.values()))
    return result

def safe_parse(filename,data):
    try:
        # Scrub all secrets from the worker environment. Never use a filename
        # as a path. A timeout and resource limits bound PDF/DOCX parsing.
        child_env={k:v for k,v in os.environ.items() if k in {"PATH","SYSTEMROOT","WINDIR","TEMP","TMP","LANG","LC_ALL","PYTHONPATH","VIRTUAL_ENV"}}
        p=subprocess.run([sys.executable,"-m","app.parse_upload"],cwd=BASE,
            input=json.dumps({"filename":filename,"content_base64":data}).encode(),
            capture_output=True,timeout=10,env=child_env)
        if p.returncode:raise ValueError("Document could not be parsed within safe resource limits.")
        parsed=json.loads(p.stdout)
        if "error" in parsed:raise ValueError(parsed["error"])
        return parsed["title"],[(page,text) for page,text in parsed["pages"]]
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Document parsing timed out.") from exc

def provider_failure(exc):
    if isinstance(exc,llm.QuotaExceeded):return HTTPException(429,str(exc))
    if isinstance(exc,llm.ProviderError):return HTTPException(502,str(exc))
    print("Knowledge Desk execution failed:",type(exc).__name__,flush=True)
    return HTTPException(502,"Retrieval or indexing failed. Check server configuration.")

class AskBody(BaseModel):
    question: str=Field(min_length=1,max_length=2000)
    top_k: int=Field(default=4,ge=1,le=6)
    doc_ids: list[str]|None=Field(default=None,max_length=12)
    consent:bool=False
    strategy: Literal["auto","focused","overview"]="auto"

class UploadBody(BaseModel):
    filename: str=Field(min_length=1,max_length=240)
    content_base64: str=Field(min_length=1,max_length=2_800_000)
    consent:bool=False

@app.get("/")
def home():return FileResponse(BASE/"web"/"index.html")

@app.get("/api/health")
def health():
    return {"status":"ok","vector_store":STORE,"embedding_model":offline.embedder.model,
        "answer_mode":"local","dataset":"synthetic","uploads_enabled":True,"live_llm":False,
        "model":None,"private_uploads":True,"byok_available":True,"hosted_available":llm.mode()=="openai",
        "provider_calls_remaining":None,"pipeline_streaming":True,"pipeline_version":3,"adaptive_retrieval":True}

@app.get("/api/documents")
def documents(request:Request):
    _,private=session(request)
    base=offline.store
    public=[{**d,"private":False} for d in base.documents()]
    personal=[{**d,"private":True} for d in private.store.documents()] if private else []
    return list({d["id"]:d for d in public+personal}.values())

def prepare_ask(body,request):
    if not body.question.strip():raise HTTPException(400,"Enter a question.")
    if body.doc_ids==[]:raise HTTPException(400,"Select at least one document.")
    credentials=resolve(request)
    if credentials.mode=="openai" and not body.consent:
        raise HTTPException(400,"Confirm that selected document text and your question will be sent to OpenAI.")
    guard.check(request)
    _,private=session(request)
    return credentials,private

def execute_ask(body,credentials,private,on_event=None):
    trace=Trace("query",on_event)
    t=time.monotonic()
    with guard,llm.use_key(credentials.key),llm.track() as usage:
        try:
            with trace.step("guardrails","Validate question and check for obvious credentials or unexpected controls.") as event:
                checks={"non_empty":bool(body.question.strip()),"length_within_limit":len(body.question)<=2000,
                    "no_obvious_credential":not llm.contains_credential(body.question),
                    "no_unexpected_controls":not any(ord(c)<32 and c not in "\n\r\t" for c in body.question)}
                event["metadata"].update(checks=checks,characters=len(body.question),execution_mode=credentials.source,
                    note="Limited deterministic checks, not comprehensive moderation or prompt-injection protection.")
                if not all(checks.values()):
                    event["status"]="blocked";event["detail"]="The input did not pass the request guardrails."
            if not all(checks.values()):
                raise HTTPException(400,"Do not include credentials or unexpected control characters in questions; use the API key field.")
            with trace.step("scope","Resolve documents within the current private session and public library.") as event:
                available=CompositeStore(offline.store,private.store if private else None)
                records=available.documents()
                selected_records=[d for d in records if body.doc_ids is None or d["id"] in body.doc_ids]
                valid=body.doc_ids is None or set(body.doc_ids)<={d["id"] for d in records}
                event["metadata"].update(ownership_valid=valid,documents=len(selected_records),chunks=sum(d["chunks"] for d in selected_records),
                    selected_documents=[{"id":d["id"],"title":d["title"],"chunks":d["chunks"]} for d in selected_records],requested_top_k=body.top_k)
                if not valid:
                    event["status"]="blocked";event["detail"]="A selected document is not available in this session."
                else:
                    scope_chunks=available.snapshot(body.doc_ids)
                    private_ids={d["id"] for d in private.store.documents()} if private else set()
                    private_only=bool(selected_records) and all(d["id"] in private_ids for d in selected_records)
                    plan=choose_strategy(body.question,body.strategy,scope_chunks,private_only,credentials.mode=="openai")
                    event["metadata"].update(requested_strategy=body.strategy,retrieval_strategy=plan.mode,route_reason=plan.reason,
                        selected_private_documents=sum(d["id"] in private_ids for d in selected_records))
            if not valid:raise HTTPException(400,"Some selected documents have expired or are not in your session. Refresh the document list.")
            if plan.mode=="overview":
                # Only the ownership-checked snapshot can enter the context. No
                # embedding request is necessary for direct document coverage.
                selected=RagEngine("openai" if credentials.mode=="openai" else "local",credentials.mode)
                view=available
                trace.skip("document_index","Selected document context route; no new vector index is needed.",
                    {"retrieval_strategy":plan.mode,"available_chunks":len(scope_chunks),"provider_calls":0})
            elif credentials.mode=="openai":
                with trace.step("document_index","Embed selected passages into a request-local semantic index.") as event:
                    selected=live_view(private,body.doc_ids)
                    view=selected.store
                    event["metadata"].update(model=selected.embedder.model,dimensions=selected.embedder.dims,
                        indexed_chunks=len(view.snapshot()),storage="Request-local memory",retained_after_run=False)
            else:
                with trace.step("document_index","Open the existing offline vector index.") as event:
                    selected=preview_engine()
                    view=CompositeStore(selected.store,private.store if private else None)
                    event["metadata"].update(model=selected.embedder.model,dimensions=selected.embedder.dims,
                        available_chunks=sum(d["chunks"] for d in selected_records),storage=view.name,method="Reuse pre-indexed local vectors")
                    event["detail"]="Reused the local index; documents were not re-embedded for this query."
            out=selected.ask(body.question.strip(),body.top_k,body.doc_ids,view=view,trace=trace,strategy=plan.mode,scope_chunks=scope_chunks if plan.mode=="overview" else None)
            with trace.step("response","Package the answer, sources and execution measurements.") as event:
                event["metadata"].update(answer_status=out["status"],passages=len(out["sources"]),cited_passages=sum(bool(s.get("cited")) for s in out["sources"]),provider_calls=usage["calls"])
        except (HTTPException,TraceCancelled):raise
        except Exception as exc:raise provider_failure(exc)
    return {**out,"credential_mode":credentials.source,"usage":usage,"elapsed_ms":round((time.monotonic()-t)*1000),"trace":trace.result()}

@app.post("/api/ask")
def ask(body:AskBody,request:Request):
    credentials,private=prepare_ask(body,request)
    return execute_ask(body,credentials,private)

@app.post("/api/ask/stream")
def ask_stream(body:AskBody,request:Request):
    credentials,private=prepare_ask(body,request)
    events=queue.Queue()
    disconnected=threading.Event()
    def publish(event):
        if disconnected.is_set():raise TraceCancelled()
        events.put({"type":"stage",**event})
    def worker():
        nonlocal credentials,private
        try:
            result=execute_ask(body,credentials,private,on_event=publish)
            if not disconnected.is_set():events.put({"type":"result","data":result})
        except TraceCancelled:pass
        except HTTPException as exc:
            if not disconnected.is_set():events.put({"type":"error","detail":exc.detail,"status":exc.status_code})
        except Exception:
            if not disconnected.is_set():events.put({"type":"error","detail":"The retrieval workflow did not complete.","status":502})
        finally:
            credentials=None;private=None
            events.put(None)
    async def generate():
        import asyncio
        threading.Thread(target=worker,daemon=True).start()
        try:
            while True:
                # Poll the request-local event queue without occupying the event loop.
                try:item=await asyncio.to_thread(events.get,True,5)
                except queue.Empty:item={"type":"heartbeat"}
                if item is None:return
                yield json.dumps(item,ensure_ascii=False)+"\n"
        finally:disconnected.set()
    return StreamingResponse(generate(),media_type="application/x-ndjson",headers={"X-Accel-Buffering":"no"})

@app.post("/api/documents")
def upload(body:UploadBody,request:Request,response:Response):
    # Upload is always local. Never accept a key on this endpoint.
    if request.headers.get("authorization"):
        raise HTTPException(400,"Do not send an API key when uploading documents. Enter it for a live question.")
    guard.check(request)
    token,private=session(request)
    # A prospective new session is not inserted until the document is parsed.
    if private is None:
        private=PrivateSession(time.monotonic()+TTL,MemoryStore())
        token=secrets.token_urlsafe(32)
    trace=Trace("ingestion")
    with guard,llm.track() as usage:
        try:
            with trace.step("parse","Extract text in a restricted parser process.") as event:
                title,pages=safe_parse(body.filename,body.content_base64)
                characters=sum(len(t) for _,t in pages)
                if characters>30_000:raise ValueError("Extracted text exceeds 30,000 characters.")
                if llm.contains_credential(title) or any(llm.contains_credential(t) for _,t in pages):
                    raise ValueError("A possible API credential was detected. Remove credentials before uploading.")
                event["metadata"].update(file_type=Path(title).suffix.lower(),pages_or_text_units=len(pages),
                    extracted_characters=characters,document=title,parser="Restricted subprocess")
            selected=offline
            with trace.step("chunk","Split extracted text into bounded, section-aware passages.") as event:
                digest,pieces=selected.prepare(title,pages,MAX_CHUNKS)
                sizes=[len(chunk.split()) for _,_,chunk in pieces]
                event["metadata"].update(chunks=len(pieces),max_words_per_chunk=180,word_overlap=30,
                    min_chunk_words=min(sizes),max_chunk_words=max(sizes),
                    sections=list(dict.fromkeys(section for _,section,_ in pieces))[:32],
                    passages=[{"id":f"{digest}-{i+1}","section":section,"page":page,"words":sizes[i]} for i,(page,section,_) in enumerate(pieces)])
            # Keep quotas and writer mutation atomic within this private store.
            with private.store.lock:
                existing=private.store.documents()
                if len(existing)>=MAX_DOCS and digest not in {x["id"] for x in existing}:
                    raise ValueError("Your private workspace already has three documents. Clear uploads first.")
                if digest in {x["id"] for x in existing}:
                    result=next(x for x in existing if x["id"]==digest)
                    trace.skip("embedding","Identical document is already indexed in your session.")
                    trace.skip("index","Reused existing private document.",{"chunks":result["chunks"]})
                else:
                    with trace.step("embedding","Create local word/bigram vectors for the new passages.") as event:
                        chunks=selected.build_chunks(digest,title,pieces)
                        event["metadata"].update(model=selected.embedder.model,dimensions=selected.embedder.dims,vectors=len(chunks),provider_calls=0)
                    with trace.step("index","Upsert vectors into the private in-memory document store.") as event:
                        private.store.upsert(chunks)
                        result={"id":digest,"title":title,"chunks":len(chunks)}
                        event["metadata"].update(document_id=digest,indexed_chunks=len(chunks),storage="Private session memory",ttl_minutes=30)
        except ValueError as exc:
            return JSONResponse(status_code=400,content={"detail":str(exc),"trace":trace.result()})
        except Exception as exc:
            failure=provider_failure(exc)
            return JSONResponse(status_code=failure.status_code,content={"detail":failure.detail,"trace":trace.result()})
    with lock:
        prune()
        if token not in sessions and len(sessions)>=MAX_SESSIONS:
            # Evict oldest by expiry to stay within the 512 MB free instance.
            sessions.pop(min(sessions,key=lambda k:sessions[k].expires))
        private.expires=time.monotonic()+TTL
        sessions[token]=private
    response.set_cookie(COOKIE,token,max_age=TTL,httponly=True,samesite="strict",
        secure=os.getenv("RENDER","").lower()=="true",path="/")
    return {**result,"private":True,"expires_in_minutes":30,"index_mode":"local","usage":usage,"trace":trace.result()}

@app.delete("/api/documents/session")
def clear_uploads(request:Request,response:Response):
    token=request.cookies.get(COOKIE,"")
    with lock:sessions.pop(token,None)
    response.delete_cookie(COOKIE,path="/")
    return {"cleared":True}
