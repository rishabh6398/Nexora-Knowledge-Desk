"""Real streamed stage timings, evidence decisions, ingestion, and BYOK boundaries."""
import base64
import io
import json
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.guard import Guard
from app.trace import QUERY_STAGES,INGEST_STAGES
from app import llm
from test_live_contract import fake

A="sk-test-"+ "A"*24
B="sk-test-"+ "B"*24

def auth(key):return {"X-Nexora-Mode":"byok","Authorization":"Bearer "+key}
def preview():return {"X-Nexora-Mode":"preview"}
def read_stream(client,body,headers):
    response=client.post("/api/ask/stream",json=body,headers=headers)
    assert response.status_code==200,response.text
    return [json.loads(l) for l in response.text.splitlines()]

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.guard=patch("app.main.guard",Guard(per_minute=100,global_minute=200));self.guard.start();self.addCleanup(self.guard.stop)
    def end_stages(self,events):
        return {e["stage"]:e for e in events if e.get("type")=="stage" and e["status"]!="running"}
    def test_offline_stream_matches_actual_retrieval(self):
        with TestClient(app) as c,patch("app.llm.open_provider") as provider:
            events=read_stream(c,{"question":"What is the P1 support response target?","top_k":2},preview())
        end=self.end_stages(events);result=events[-1]["data"]
        self.assertEqual(tuple(end),QUERY_STAGES)
        self.assertEqual(result["status"],"answered")
        self.assertEqual(result["usage"]["calls"],0)
        self.assertEqual([e["elapsed_ms"] for e in events[:-1]],[*sorted(e["elapsed_ms"] for e in events[:-1])])
        self.assertEqual(end["review"]["status"],"skipped")
        for name,stage in end.items():
            if name=="review":continue
            self.assertEqual(stage["status"],"done")
            self.assertGreaterEqual(stage["duration_ms"],0)
        self.assertEqual(end["query_embedding"]["metadata"]["dimensions"],512)
        candidates=end["filter"]["metadata"]["candidates"]
        chosen=[e for e in candidates if e["decision"]=="Selected"]
        self.assertEqual([x["id"] for x in chosen],[x["id"] for x in result["sources"]])
        self.assertEqual([x["similarity"] for x in chosen],[x["score"] for x in result["sources"]])
        self.assertTrue(all(end["citations"]["metadata"]["checks"].values()))
        provider.assert_not_called()
    def test_insufficient_evidence_skips_answer(self):
        with TestClient(app) as c,patch("app.llm.open_provider") as provider:
            events=read_stream(c,{"question":"What is Nexora's office parking fee?"},preview())
        end=self.end_stages(events)
        self.assertEqual(end["filter"]["status"],"blocked")
        for stage in ("context","answer","review","citations"):self.assertEqual(end[stage]["status"],"skipped")
        self.assertEqual(events[-1]["data"]["status"],"insufficient_evidence")
        provider.assert_not_called()
    def test_private_ingestion_trace_and_duplicate(self):
        payload={"filename":"equipment.txt","content_base64":base64.b64encode(b"# Equipment\nThe fictional equipment reimbursement is INR 7500.").decode()}
        with TestClient(app) as a,TestClient(app) as b,patch("app.llm.open_provider") as provider:
            upload=a.post("/api/documents",json=payload).json()
            terminal=[e for e in upload["trace"]["events"] if e["status"]!="running"]
            self.assertEqual(tuple(e["stage"] for e in terminal),INGEST_STAGES)
            self.assertEqual(terminal[-1]["metadata"]["indexed_chunks"],upload["chunks"])
            self.assertGreater(terminal[0]["metadata"]["extracted_characters"],0)
            self.assertTrue(all(e["duration_ms"]>=0 for e in terminal))
            duplicate=a.post("/api/documents",json=payload).json()
            self.assertEqual([e["status"] for e in duplicate["trace"]["events"]][-2:],["skipped","skipped"])
            blocked=read_stream(b,{"question":"What is equipment reimbursement?","doc_ids":[upload["id"]],"consent":True},auth(B))
            self.assertEqual(blocked[-1]["type"],"error")
            self.assertEqual(self.end_stages(blocked)["scope"]["status"],"blocked")
            self.assertNotIn("retrieval",self.end_stages(blocked))
            self.assertNotIn("INR 7500",json.dumps(blocked))
            ok=read_stream(a,{"question":"What is the fictional equipment reimbursement?","doc_ids":[upload["id"]]},preview())
            self.assertIn("7500",ok[-1]["data"]["answer"])
            provider.assert_not_called()
    def test_byok_stream_concurrent_request_isolation(self):
        seen={A:0,B:0};lock=threading.Lock();barrier=threading.Barrier(2)
        def transport(req):
            key=req.get_header("Authorization").removeprefix("Bearer ")
            self.assertIn(key,seen)
            self.assertEqual(llm.effective_key(),key)
            raw=req.data.decode()
            self.assertNotIn(A,raw);self.assertNotIn(B,raw)
            with lock:
                seen[key]+=1;first=seen[key]==1
            if first:barrier.wait(timeout=12)
            return io.BytesIO(json.dumps(fake(req.full_url.split("/v1/")[-1],json.loads(raw))).encode())
        def run(key):
            with TestClient(app) as c:
                events=read_stream(c,{"question":"What is the P1 support response target?","consent":True},auth(key))
                result=events[-1]["data"];end=self.end_stages(events)
                self.assertEqual(result["credential_mode"],"byok")
                self.assertEqual(end["document_index"]["metadata"]["dimensions"],1536)
                self.assertEqual(end["query_embedding"]["metadata"]["provider_usage"]["calls"],1)
                self.assertEqual(end["answer"]["metadata"]["provider_usage"]["calls"],1)
                self.assertEqual(end["review"]["metadata"]["provider_usage"]["calls"],1)
                self.assertNotIn(A,json.dumps(events));self.assertNotIn(B,json.dumps(events))
                self.assertEqual(result["usage"]["calls"],sum(e["metadata"].get("provider_usage",{}).get("calls",0) for e in end.values()))
        with patch.dict(os.environ,{"MAX_PROVIDER_CALLS_24H":"500"}),patch("app.llm.open_provider",side_effect=transport):
            with ThreadPoolExecutor(2) as pool:
                r=[pool.submit(run,key) for key in (A,B)]
                for f in r:f.result(timeout=30)
        self.assertEqual(seen,{A:4,B:4});self.assertFalse(llm.effective_key())
    def test_guardrail_does_not_echo_key_or_call_provider(self):
        with TestClient(app) as c,patch("app.llm.open_provider") as provider:
            events=read_stream(c,{"question":"Explain "+A,"consent":True},auth(A))
        self.assertEqual(events[-1]["type"],"error")
        self.assertEqual(self.end_stages(events)["guardrails"]["status"],"blocked")
        self.assertNotIn(A,json.dumps(events));provider.assert_not_called()
    def test_invalid_citations_visible_and_answer_suppressed(self):
        def invalid(endpoint,payload):
            if endpoint=="embeddings":return fake(endpoint,payload)
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"status":"answered","claims":[{"text":"Unsupported claim","citations":[99]}]})}}]}
        with TestClient(app) as c,patch("app.llm.request",side_effect=invalid):
            events=read_stream(c,{"question":"What is the P1 support response target?","consent":True},auth(A))
        result=events[-1]["data"]
        self.assertEqual(result["status"],"needs_review")
        self.assertNotIn("Unsupported claim",result["answer"])
        self.assertEqual(self.end_stages(events)["citations"]["status"],"blocked")

if __name__=="__main__":unittest.main()
