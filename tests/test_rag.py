import base64
import io
import math
import unittest
from pathlib import Path
from app.rag import RagEngine, hashed_embedding, read_upload
import os
os.environ["NEXORA_MODE"]="local"
from app.main import app
from fastapi.testclient import TestClient
from pypdf import PdfWriter

BASE=Path(__file__).parents[1]
class RagTests(unittest.TestCase):
    def setUp(self):
        self.engine=RagEngine()
        self.engine.seed(BASE/"data")
    def test_ingestion_idempotent(self):
        self.assertEqual(len(self.engine.store.documents()),5)
        self.engine.seed(BASE/"data")
        self.assertEqual(len(self.engine.store.documents()),5)
    def test_retrieval_and_citations(self):
        res=self.engine.ask("How much annual leave do employees receive?")
        self.assertEqual(res["status"],"answered")
        self.assertIn("18 business days",res["answer"])
        self.assertEqual(res["sources"][0]["title"],"Employee Handbook")
        self.assertIn("[1]",res["answer"])
    def test_sla(self):
        res=self.engine.ask("What is the P1 support response target?")
        self.assertIn("4 business hours",res["answer"])
    def test_unknown_question(self):
        res=self.engine.ask("What is Nexora's office parking fee?")
        self.assertEqual(res["status"],"insufficient_evidence")
        self.assertEqual(res["sources"],[])
    def test_document_filter(self):
        doc=next(x for x in self.engine.store.documents() if x["title"]=="Security Policy")
        res=self.engine.ask("How much annual leave do employees receive?",doc_ids=[doc["id"]])
        self.assertEqual(res["status"],"insufficient_evidence")
    def test_upload_and_retrieve(self):
        title,pages=read_upload("test.md",base64.b64encode(b"# Reimbursement\nThe annual equipment reimbursement is INR 7,500.").decode())
        new=self.engine.ingest(title,pages)
        res=self.engine.ask("What is the annual equipment reimbursement?",doc_ids=[new["id"]])
        self.assertIn("7,500",res["answer"])
    def test_upload_errors(self):
        with self.assertRaises(ValueError):read_upload("bad.exe",base64.b64encode(b"test").decode())
        with self.assertRaises(ValueError):read_upload("bad.md","!!")
    def test_sample_pdf_ingest(self):
        pdf=BASE/"data"/"upload_samples"/"equipment_allowance.pdf"
        title,pages=read_upload(pdf.name,base64.b64encode(pdf.read_bytes()).decode())
        doc=self.engine.ingest(title,pages)
        res=self.engine.ask("What is the annual equipment reimbursement?",doc_ids=[doc["id"]])
        self.assertIn("7,500",res["answer"])
        self.assertEqual(res["sources"][0]["page"],1)
    def test_pdf_blank(self):
        p=PdfWriter();p.add_blank_page(width=100,height=100);b=io.BytesIO();p.write(b)
        title,pages=read_upload("blank.pdf",base64.b64encode(b.getvalue()).decode())
        with self.assertRaises(ValueError):self.engine.ingest(title,pages)
    def test_embedding_norm(self):
        v=hashed_embedding("document retrieval and semantic search");self.assertAlmostEqual(sum(x*x for x in v),1)
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get("/").status_code,200)
        self.assertEqual(c.get("/api/health").json()["dataset"],"synthetic")
        self.assertEqual(c.post("/api/ask",json={"question":"What is the P1 support response target?"}).json()["status"],"answered")
        r=c.post("/api/documents",json={"filename":"demo-test.txt","content_base64":base64.b64encode(b"Locker code is a fictional string ZXQ123.").decode()})
        self.assertEqual(r.status_code,200)
        self.assertEqual(c.post("/api/ask",json={"question":" "}).status_code,400)
if __name__=="__main__":unittest.main()
