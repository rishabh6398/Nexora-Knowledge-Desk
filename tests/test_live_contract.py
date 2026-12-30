"""Provider protocol and private upload tests; no external model calls."""
import base64
import io
import json
import unittest
import zipfile
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.rag import RagEngine,hashed_embedding,read_upload
from app.main import app

def review_fixture(payload):
    context=json.loads(payload["messages"][-1]["content"])
    sources={s["citation"]:s["text"] for s in context["sources"]}
    reviews=[{"claim_id":c["claim_id"],"decision":"keep","reason":"supported","text":c["text"],
        "evidence":[{"citation":i,"quote":" ".join(sources[i].split()[:12])[:240]} for i in c["citations"]]} for c in context["claims"]]
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"reviews":reviews})}}]}

def fake(endpoint,payload):
    if endpoint=="embeddings":
        # Deterministic fixture vectors stand in for ONLY the provider response.
        return {"data":[{"index":i,"embedding":hashed_embedding(t,payload["dimensions"])} for i,t in enumerate(payload["input"])]}
    if payload["response_format"]["json_schema"]["name"]=="citation_review":return review_fixture(payload)
    assert payload["max_completion_tokens"]==800
    assert payload["response_format"]["json_schema"]["name"]=="grounded_answer"
    context=json.loads(payload["messages"][-1]["content"])
    assert context["sources"] and context["sources"][0]["citation"]==1
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"status":"answered","claims":[{"text":"Model-generated test response","citations":[1]}]})}}]}

class LiveContracts(unittest.TestCase):
    def test_model_embeddings_and_generated_citations(self):
        with patch("app.llm.request",side_effect=fake) as provider:
            engine=RagEngine("openai","openai")
            engine.ingest("Policy",[(None,"The annual equipment reimbursement is INR 7500.")])
            res=engine.ask("What is the annual equipment reimbursement?")
        self.assertEqual(res["status"],"answered")
        self.assertEqual(res["answer"],"Model-generated test response [1]")
        self.assertEqual(provider.call_count,4)
    def test_private_upload_isolation_and_clear(self):
        a=TestClient(app);b=TestClient(app)
        data=base64.b64encode(b"# Project\\nThe fictional performance target is 984 widgets per quarter.".replace(b"\\n",b"\n")).decode()
        r=a.post("/api/documents",json={"filename":"isolated-test.md","content_base64":data,"consent":True})
        self.assertEqual(r.status_code,200,r.text)
        docid=r.json()["id"]
        self.assertIn(docid,{d["id"] for d in a.get("/api/documents").json()})
        self.assertNotIn(docid,{d["id"] for d in b.get("/api/documents").json()})
        self.assertEqual(b.post("/api/ask",json={"question":"performance target","doc_ids":[docid]}).status_code,400)
        a_response=a.post("/api/ask",json={"question":"What is the fictional performance target?","doc_ids":[docid]})
        self.assertEqual(a_response.status_code,200,a_response.text)
        self.assertIn("984 widgets",a_response.json()["answer"])
        self.assertEqual(a.delete("/api/documents/session").status_code,200)
        self.assertNotIn(docid,{d["id"] for d in a.get("/api/documents").json()})
    def test_docx(self):
        b=io.BytesIO()
        with zipfile.ZipFile(b,"w") as z:
            z.writestr("word/document.xml",'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Sample project budget is 99 credits.</w:t></w:r></w:p></w:body></w:document>')
        title,pages=read_upload("project.docx",base64.b64encode(b.getvalue()).decode())
        self.assertIn("99 credits",pages[0][1])
