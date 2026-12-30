from pathlib import Path
import os
import json
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .rag import RagEngine, MemoryStore, CompositeStore
from .guard import Guard, BodyLimit
from . import llm
from .byok import resolve, SecurityHeaders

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
app=FastAPI(title="Nexora Knowledge Desk",version="3.0.0")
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
        "provider_calls_remaining":None}

@app.get("/api/documents")
def documents(request:Request):
    _,private=session(request)
    base=offline.store
    public=[{**d,"private":False} for d in base.documents()]
    personal=[{**d,"private":True} for d in private.store.documents()] if private else []
    return list({d["id"]:d for d in public+personal}.values())

@app.post("/api/ask")
def ask(body: AskBody,request:Request):
    if not body.question.strip():raise HTTPException(400,"Enter a question.")
    if body.doc_ids==[]:raise HTTPException(400,"Select at least one document.")
    credentials=resolve(request)
    if credentials.mode=="openai" and not body.consent:
        raise HTTPException(400,"Confirm that selected document text and your question will be sent to OpenAI.")
    guard.check(request)
    _,private=session(request)
    t=time.monotonic()
    with guard,llm.use_key(credentials.key),llm.track() as usage:
        try:
            if llm.contains_credential(body.question):
                raise HTTPException(400,"Do not include credentials in questions; use the API key field.")
            # Validate ownership before making any provider call.
            available=CompositeStore(offline.store,private.store if private else None)
            if body.doc_ids and not set(body.doc_ids)<={d["id"] for d in available.documents()}:
                raise HTTPException(400,"Some selected documents have expired or are not in your session. Refresh the document list.")
            if credentials.mode=="openai":
                selected=live_view(private,body.doc_ids)
                view=selected.store
            else:
                selected=preview_engine()
                view=CompositeStore(selected.store,private.store if private else None)
            out=selected.ask(body.question.strip(),body.top_k,body.doc_ids,view=view)
        except HTTPException:raise
        except Exception as exc:raise provider_failure(exc)
    return {**out,"credential_mode":credentials.source,"usage":usage,"elapsed_ms":round((time.monotonic()-t)*1000)}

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
    with guard,llm.track() as usage:
        try:
            title,pages=safe_parse(body.filename,body.content_base64)
            if sum(len(t) for _,t in pages)>30_000:
                raise ValueError("Extracted text exceeds 30,000 characters.")
            if llm.contains_credential(title) or any(llm.contains_credential(t) for _,t in pages):
                raise ValueError("A possible API credential was detected. Remove credentials before uploading.")
            selected=offline
            digest,_=selected.prepare(title,pages,MAX_CHUNKS)
            # Hold mutation lock only for this session's quotas and ingestion
            # while allowing unrelated reads; concurrency is bounded globally.
            with private.store.lock:
                existing=private.store.documents()
                if len(existing)>=MAX_DOCS and digest not in {x["id"] for x in existing}:
                    raise ValueError("Your private workspace already has three documents. Clear uploads first.")
                if digest in {x["id"] for x in existing}:
                    result=next(x for x in existing if x["id"]==digest)
                else:result=selected.ingest(title,pages,target=private.store,max_chunks=MAX_CHUNKS)
        except ValueError as exc:raise HTTPException(400,str(exc))
        except Exception as exc:raise provider_failure(exc)
    with lock:
        prune()
        if token not in sessions and len(sessions)>=MAX_SESSIONS:
            # Evict oldest by expiry to stay within the 512 MB free instance.
            sessions.pop(min(sessions,key=lambda k:sessions[k].expires))
        private.expires=time.monotonic()+TTL
        sessions[token]=private
    response.set_cookie(COOKIE,token,max_age=TTL,httponly=True,samesite="strict",
        secure=os.getenv("RENDER","").lower()=="true",path="/")
    return {**result,"private":True,"expires_in_minutes":30,"index_mode":"local","usage":usage}

@app.delete("/api/documents/session")
def clear_uploads(request:Request,response:Response):
    token=request.cookies.get(COOKIE,"")
    with lock:sessions.pop(token,None)
    response.delete_cookie(COOKIE,path="/")
    return {"cleared":True}
