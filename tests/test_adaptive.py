"""Regression coverage for broad résumé queries and private document context routing.

All documents and provider responses are fictional. No visitor key or real
résumé is accessed by these tests.
"""
import base64
import io
import json
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.guard import Guard
from app.rag import RagEngine,Chunk
from app.retrieval import choose_strategy, cover, byte_size
from test_live_contract import fake,review_fixture

KEY="sk-test-"+"V"*24
RESUME="# Fictional resume\nFictional applicant with backend development background.\n\n# Example Systems\nSoftware developer from January 2020 to December 2022. Built Python services and APIs.\n\n# Example Intelligence\nAI engineer from January 2023 to December 2025. Designed retrieval and agent workflows."
QUESTION="whats my overall experience"

def upload(c,name,text):
    data={"filename":name,"content_base64":base64.b64encode(text.encode()).decode()}
    r=c.post("/api/documents",json=data)
    assert r.status_code==200,r.text
    return r.json()
def events(c,body,live=True):
    headers={"X-Nexora-Mode":"byok","Authorization":"Bearer "+KEY} if live else {"X-Nexora-Mode":"preview"}
    r=c.post("/api/ask/stream",json=body,headers=headers)
    assert r.status_code==200,r.text
    return [json.loads(line) for line in r.text.splitlines()]
def terminal(records):
    return {e["stage"]:e for e in records if e.get("type")=="stage" and e["status"]!="running"}

class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.guard=patch("app.main.guard",Guard(per_minute=100,global_minute=200));self.guard.start();self.addCleanup(self.guard.stop)
    def test_resume_overview_gets_all_selected_document_text_without_embedding_calls(self):
        calls=[]
        def provider(req):
            self.assertEqual(req.get_header("Authorization"),"Bearer "+KEY)
            endpoint=req.full_url.split("/v1/")[-1];calls.append(endpoint)
            payload=json.loads(req.data)
            self.assertEqual(endpoint,"chat/completions")
            context=json.loads(payload["messages"][-1]["content"])
            if payload["response_format"]["json_schema"]["name"]=="citation_review":
                self.assertNotIn("unselected confidential marker",json.dumps(context))
                self.assertEqual(len(context["sources"]),2)
                return io.BytesIO(json.dumps(review_fixture(payload)).encode())
            self.assertEqual(context["retrieval_strategy"],"overview")
            self.assertTrue(context["document_coverage"]["complete_coverage"])
            text=" ".join(s["text"] for s in context["sources"])
            self.assertIn("January 2020 to December 2022",text)
            self.assertIn("January 2023 to December 2025",text)
            self.assertNotIn("unselected confidential marker",text)
            refs=[s["citation"] for s in context["sources"] if "Software developer from" in s["text"] or "AI engineer from" in s["text"]]
            self.assertEqual(len(refs),2)
            self.assertNotIn(KEY,json.dumps(payload))
            result={"status":"answered","claims":[{"text":"Approximately six years across the two documented non-overlapping roles.","citations":refs}]}
            return io.BytesIO(json.dumps({"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}],"usage":{"prompt_tokens":200,"completion_tokens":45}}).encode())
        with TestClient(app) as c,TestClient(app) as other,patch("app.llm.open_provider",side_effect=provider):
            doc=upload(c,"fictional-resume.md",RESUME)
            upload(c,"unselected.md","unselected confidential marker")
            r=events(c,{"question":QUESTION,"doc_ids":[doc["id"]],"consent":True})
            self.assertEqual(r[-1]["type"],"result",r)
            d=r[-1]["data"];end=terminal(r)
            self.assertEqual(d["status"],"answered");self.assertEqual(d["retrieval_strategy"],"overview")
            self.assertEqual(d["document_coverage"]["included_chunks"],doc["chunks"])
            self.assertEqual(d["usage"]["calls"],2)
            self.assertEqual(end["document_index"]["status"],"skipped")
            self.assertEqual(end["query_embedding"]["status"],"skipped")
            self.assertIn("six years",d["answer"])
            self.assertTrue(all("score" not in src for src in d["sources"]))
            self.assertNotIn(KEY,json.dumps(r))
            blocked=events(other,{"question":QUESTION,"doc_ids":[doc["id"]],"consent":True})
            self.assertEqual(blocked[-1]["type"],"error")
            self.assertEqual(terminal(blocked)["scope"]["status"],"blocked")
            self.assertEqual(calls,["chat/completions","chat/completions"])
    def test_small_private_document_targeted_question_uses_context_in_auto(self):
        self.assertEqual(choose_strategy("Who was the employer?","auto",
            [Chunk("a-1","a","resume","Experience",1,"Example Systems",[])],True,True).mode,"overview")
        self.assertEqual(choose_strategy("What is the P1 support response target?","auto",[],False,True).mode,"focused")
        self.assertEqual(choose_strategy(QUESTION,"focused",[],True,True).mode,"focused")
    def test_offline_overview_shows_document_excerpts_and_no_provider_calls(self):
        with TestClient(app) as c,patch("app.llm.open_provider") as provider:
            doc=upload(c,"resume.md",RESUME)
            r=events(c,{"question":QUESTION,"doc_ids":[doc["id"]]},live=False)
        d=r[-1]["data"];self.assertEqual(d["retrieval_strategy"],"overview")
        self.assertIn("Offline document preview",d["answer"])
        self.assertEqual(d["document_coverage"]["included_chunks"],doc["chunks"])
        self.assertEqual(d["usage"]["calls"],0);provider.assert_not_called()
    def test_focused_live_low_relevance_still_passes_candidates_to_model(self):
        def provider(endpoint,payload):
            if endpoint=="embeddings":
                # Distinct orthogonal fixture embeddings force zero similarity.
                vectors=[]
                for i,t in enumerate(payload["input"]):
                    v=[0.0]*payload["dimensions"]
                    v[0 if "Example Systems" in t else 1]=1.0
                    vectors.append({"index":i,"embedding":v})
                return {"data":vectors}
            ctx=json.loads(payload["messages"][-1]["content"])
            self.assertEqual(ctx["sources"][0]["score"],0.0)
            self.assertIn("Example Systems",ctx["sources"][0]["text"])
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"status":"insufficient_evidence","claims":[]})}}]}
        with patch("app.llm.request",side_effect=provider) as mocked:
            e=RagEngine("openai","openai")
            e.ingest("Resume",[(None,"Example Systems: worked on Python applications.")])
            result=e.ask("How long did the applicant work there?",strategy="focused")
        self.assertEqual(mocked.call_count,3)
        self.assertEqual(result["status"],"insufficient_evidence")
        self.assertEqual(len(result["sources"]),1)
    def test_context_budget_reports_partial_coverage_and_preserves_scope(self):
        chunks=[Chunk(f"{doc}-{i}",doc,doc,"Section",1,"text "+str(i)*100,[]) for doc in ("a","b") for i in range(1,4)]
        selected,meta=cover(chunks,max_bytes=byte_size(chunks[0])*2,max_chunks=2)
        self.assertFalse(meta["complete_coverage"])
        self.assertEqual(meta["included_chunks"],2)
        self.assertEqual(meta["omitted_chunks"],4)
        self.assertEqual({c.doc_id for c in selected},{"a","b"})
        self.assertLessEqual(meta["context_bytes"],meta["max_context_bytes"])
if __name__=="__main__":unittest.main()
