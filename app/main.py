from pathlib import Path
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .rag import RagEngine, read_upload

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE=Path(__file__).parents[1]
engine=RagEngine(embedding_mode=os.getenv("EMBEDDING_MODE","local"),answer_mode=os.getenv("ANSWER_MODE","local"),
                 store=os.getenv("VECTOR_STORE","memory"),database_url=os.getenv("DATABASE_URL"))
engine.seed(BASE/"data")
app=FastAPI(title="Nexora Knowledge Desk",version="1.0.0")
app.mount("/assets",StaticFiles(directory=BASE/"web"),name="assets")

class AskBody(BaseModel):
    question: str=Field(min_length=1,max_length=2000)
    top_k: int=Field(default=4,ge=1,le=8)
    doc_ids: list[str]|None=Field(default=None,max_length=100)

class UploadBody(BaseModel):
    filename: str=Field(min_length=1,max_length=240)
    content_base64: str=Field(min_length=1,max_length=7_000_000)

@app.get("/")
def home(): return FileResponse(BASE/"web"/"index.html")
@app.get("/api/health")
def health():
    return {"status":"ok","vector_store":engine.store.name,"embedding_model":engine.embedder.model,"answer_mode":engine.answer_mode,"dataset":"synthetic"}
@app.get("/api/documents")
def documents(): return engine.store.documents()
@app.post("/api/ask")
def ask(body: AskBody):
    if not body.question.strip():raise HTTPException(400,"Enter a question.")
    try:return engine.ask(body.question.strip(),body.top_k,body.doc_ids)
    except Exception:raise HTTPException(502,"Retrieval or generation failed. Check service configuration.")
@app.post("/api/documents")
def upload(body: UploadBody):
    try:
        title,pages=read_upload(body.filename,body.content_base64)
        return engine.ingest(title,pages)
    except ValueError as exc:raise HTTPException(400,str(exc))
    except Exception:raise HTTPException(502,"Document indexing failed. Check service configuration.")
