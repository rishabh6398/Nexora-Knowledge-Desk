"""Citation relevance/quote contract tests using fictional evidence and provider fixtures."""
import json
import unittest
from unittest.mock import patch
from app.citation import validate
from app.review import apply_review
from app.rag import RagEngine
from app import llm

SOURCES=[{"citation":1,"text":"Six years of software engineering experience."},
         {"citation":2,"text":"Developer from January 2020 to December 2022."},
         {"citation":3,"text":"AI engineer from January 2023 to December 2025."}]
def draft(*claims):
    return validate({"status":"answered","claims":[{"text":t,"citations":r} for t,r in claims]},{1,2,3})
def keep(cid,body,*pairs):
    return {"claim_id":cid,"decision":"keep","reason":"supported","text":body,
            "evidence":[{"citation":ref,"quote":q} for ref,q in pairs]}
def drop(cid,reason="off_topic"):
    return {"claim_id":cid,"decision":"drop","reason":reason,"text":"","evidence":[]}
def result(*records):return {"reviews":list(records)}
def response(obj):return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(obj)}}]}

class ReviewTests(unittest.TestCase):
    def test_minimal_citations_and_unrelated_claim(self):
        original=draft(("Six years of experience, currently working in AI.",[1,2,3]),("Previously a developer.",[2]))
        checked,quotes=apply_review(original,result(
            keep(1,"Six years of software engineering experience.",(1,SOURCES[0]["text"]),(1,SOURCES[0]["text"])),drop(2)),SOURCES)
        self.assertEqual(checked.answer,"Six years of software engineering experience. [1]")
        self.assertEqual(quotes,{1:[SOURCES[0]["text"]]})
        self.assertEqual(checked.metadata["removed_citations"],[2,3])
    def test_two_sources_when_needed(self):
        original=draft(("Approximately six years across the two documented roles.",[2,3]))
        checked,quotes=apply_review(original,result(keep(1,original.claims[0]["text"],
            (2,"January 2020 to December 2022"),(3,"January 2023 to December 2025"))),SOURCES)
        self.assertEqual(checked.answer,"Approximately six years across the two documented roles. [2] [3]")
        self.assertEqual(set(quotes),{2,3})
    def test_cross_claim_citation_or_fabricated_quote_block(self):
        original=draft(("Six years.",[1]),("Career background.",[2]))
        for pair in ((2,SOURCES[1]["text"]),(1,"Thirty years of experience")):
            checked,quotes=apply_review(original,result(keep(1,"Six years.",pair),drop(2)),SOURCES)
            self.assertEqual(checked.status,"needs_review");self.assertEqual(quotes,{})
            self.assertNotIn("Six years",checked.answer)
    def test_duplicate_and_missing_decisions_block(self):
        original=draft(("Six years.",[1]),("Background.",[2]))
        for records in ((drop(1),drop(1)),(drop(1),)):
            checked,_=apply_review(original,result(*records),SOURCES)
            self.assertEqual(checked.status,"needs_review")
    def test_invalid_claim_withheld_but_safe_claim_remains(self):
        original=draft(("Six years.",[1]),("Developer.",[2]))
        checked,quotes=apply_review(original,result(keep(1,"Six years.",(1,"Six years")),
            keep(2,"Developer.",(2,"not a real quote"))),SOURCES)
        self.assertEqual(checked.answer,"Six years. [1]")
        self.assertEqual(checked.metadata["review_outcome"],"partial")
        self.assertEqual(set(quotes),{1})
    def test_unsupported_answer_abstains(self):
        checked,quotes=apply_review(draft(("Unsupported answer.",[1])),result(drop(1,"unsupported")),SOURCES)
        self.assertEqual(checked.status,"insufficient_evidence");self.assertFalse(quotes)
    def test_review_request_and_cited_source_annotations(self):
        calls=[]
        def provider(endpoint,payload):
            name=payload["response_format"]["json_schema"]["name"]
            calls.append(name);context=json.loads(payload["messages"][-1]["content"])
            self.assertFalse(payload["store"])
            self.assertNotIn("sk-test-",json.dumps(payload))
            if name=="grounded_answer":
                self.assertEqual(len(context["sources"]),3)
                by_text={s["text"]:s["citation"] for s in context["sources"]}
                self.ref=by_text[SOURCES[0]["text"]]
                self.other=by_text[SOURCES[1]["text"]]
                return response({"status":"answered","claims":[{"text":"Six years of experience.", "citations":[self.ref,self.other]}]})
            self.assertEqual({s["citation"] for s in context["sources"]},{self.ref,self.other})
            return response(result(keep(1,"Six years of experience.",(self.ref,"Six years of software engineering experience."))))
        e=RagEngine("local","openai")
        for s in SOURCES:e.ingest(f"Fictional resume {s['citation']}",[(None,s["text"])])
        with patch("app.llm.request",side_effect=provider):
            out=e.ask("How many years of experience?",strategy="overview")
        self.assertEqual(calls,["grounded_answer","citation_review"])
        self.assertEqual(out["answer"],f"Six years of experience. [{self.ref}]")
        self.assertEqual([s["citation"] for s in out["sources"] if s["cited"]],[self.ref])
        self.assertTrue(next(s for s in out["sources"] if s["cited"])["supporting_quotes"])
    def test_review_provider_failure_withholds_answer(self):
        engine=RagEngine("local","openai")
        engine.ingest("Resume",[(None,SOURCES[0]["text"])])
        def provider(endpoint,payload):
            if payload["response_format"]["json_schema"]["name"]=="citation_review":raise llm.ProviderError("test")
            return response({"status":"answered","claims":[{"text":"Six years","citations":[1]}]})
        with patch("app.llm.request",side_effect=provider):
            out=engine.ask("Overall experience?",strategy="overview")
        self.assertEqual(out["status"],"needs_review")
        self.assertFalse(any(s["cited"] for s in out["sources"]))
        self.assertNotIn("Six years",out["answer"])

if __name__=="__main__":unittest.main()
