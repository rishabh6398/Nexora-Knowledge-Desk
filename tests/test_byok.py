"""Request-only keys, private document scope and execution mode switching."""
import base64
import io
import json
import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import llm
from app.main import app,sessions
from app.guard import Guard
from test_live_contract import fake

A="sk-test-"+ "A"*24
B="sk-test-"+ "B"*24
QUESTION="What is the annual equipment reimbursement?"
def auth(key):return {"X-Nexora-Mode":"byok","Authorization":"Bearer "+key}
def upload(client,title,text):
    response=client.post("/api/documents",json={"filename":title,"content_base64":base64.b64encode(text.encode()).decode()})
    assert response.status_code==200,response.text
    return response.json()["id"]

class BYOKTests(unittest.TestCase):
    def setUp(self):
        self.guard=patch("app.main.guard",Guard(per_minute=50,global_minute=100))
        self.guard.start()
        self.addCleanup(self.guard.stop)
    def test_private_upload_scope_and_mode_switch(self):
        seen=[]
        def provider(req):
            key=req.get_header("Authorization").removeprefix("Bearer ")
            self.assertEqual(llm.effective_key(),key)
            raw=req.data.decode()
            self.assertNotIn(A,raw)
            self.assertNotIn(B,raw)
            self.assertNotIn("another workspace secret marker" if key==A else "INR 7500",raw)
            seen.append(key)
            return io.BytesIO(json.dumps(fake(req.full_url.split("/v1/")[-1],json.loads(raw))).encode())
        with TestClient(app) as a,TestClient(app) as b,patch.dict(os.environ,{"MAX_PROVIDER_CALLS_24H":"500"}),patch("app.llm.open_provider",side_effect=provider):
            aid=upload(a,"equipment-a.txt","The annual equipment reimbursement is INR 7500.")
            bid=upload(b,"equipment-b.txt","The annual equipment reimbursement is INR 8000, another workspace secret marker.")
            self.assertFalse(seen)
            body={"question":QUESTION,"doc_ids":[aid],"consent":True,"strategy":"focused"}
            self.assertEqual(b.post("/api/ask",json=body,headers=auth(B)).status_code,400)
            self.assertEqual(a.post("/api/ask",json={**body,"consent":False},headers=auth(A)).status_code,400)
            self.assertFalse(seen)
            for c,key,doc in ((a,A,aid),(b,B,bid)):
                r=c.post("/api/ask",json={**body,"doc_ids":[doc]},headers=auth(key))
                self.assertEqual(r.status_code,200,r.text)
                result=r.json()
                self.assertEqual(result["credential_mode"],"byok")
                self.assertEqual(result["answer_mode"],"openai")
                self.assertNotIn(key,r.text+str(r.headers)+str(c.cookies))
            self.assertEqual(seen,[A]*4+[B]*4)
            r=a.post("/api/ask",json=body,headers={"X-Nexora-Mode":"preview"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()["credential_mode"],"preview")
            self.assertIn("7500",r.json()["answer"])
            self.assertEqual(len(seen),8)
            self.assertIn("no-store",r.headers["cache-control"])
            self.assertIn("connect-src 'self'",a.get("/").headers["content-security-policy"])
        self.assertNotIn(A,str(sessions))
        self.assertNotIn(B,str(sessions))
        self.assertFalse(llm.effective_key())
    def test_invalid_missing_and_upload_header(self):
        with TestClient(app) as c,patch("app.llm.open_provider") as provider:
            for h in ({"X-Nexora-Mode":"byok"},auth("not-a-key"),{"X-Nexora-Mode":"preview","Authorization":"Bearer "+A}):
                r=c.post("/api/ask",json={"question":QUESTION,"consent":True},headers=h)
                self.assertEqual(r.status_code,400)
                self.assertNotIn(A,r.text)
                self.assertNotIn("not-a-key",r.text)
            r=c.post("/api/documents",json={"filename":"demo.txt","content_base64":"SGVsbG8="},headers=auth(A))
            self.assertEqual(r.status_code,400)
            self.assertNotIn(A,r.text)
            provider.assert_not_called()
