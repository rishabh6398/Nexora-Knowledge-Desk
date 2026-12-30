"""Regression tests for real model responses lacking inline citation markers."""
import json
import unittest
from unittest.mock import patch
from app.citation import validate,answer_schema
from app.rag import RagEngine
from test_live_contract import fake,review_fixture

def answered(*blocks):
    return {"status":"answered","claims":[{"text":text,"citations":ids} for text,ids in blocks]}

class CitationTests(unittest.TestCase):
    def test_server_renders_declared_references_without_inline_markers(self):
        r=validate(answered(("Critical incidents respond in four business hours.",[1,2])),{1,2})
        self.assertTrue(r.valid)
        self.assertEqual(r.status,"answered")
        self.assertEqual(r.answer,"Critical incidents respond in four business hours. [1] [2]")
        self.assertEqual(r.metadata["referenced_citations"],[1,2])
        self.assertTrue(all(r.metadata["checks"].values()))
    def test_multiple_blocks_preserve_claim_specific_references(self):
        r=validate(answered(("First claim.",[2]),("Second claim.",[1,2,1])),{1,2})
        self.assertEqual(r.answer,"First claim. [2]\n\nSecond claim. [1] [2]")
        self.assertEqual(r.metadata["validated_blocks"],2)
    def test_compatible_redundant_markers_normalized(self):
        r=validate(answered(("Supported finding [1, 2].",[1,2])),{1,2})
        self.assertTrue(r.valid)
        self.assertEqual(r.answer,"Supported finding. [1] [2]")
        self.assertEqual(r.metadata["normalized_inline_markers"],1)
    def test_invalid_and_conflicting_references_never_repaired_by_guessing(self):
        for response in [answered(("Bad claim",[99])),answered(("Bad claim [2]",[1])),
                         answered(("Bad claim",[])),answered(("Bad claim",[True])),
                         answered(("Bad claim",[1]),("No evidence",[]))]:
            with self.subTest(response=response):
                r=validate(response,{1,2})
                self.assertFalse(r.valid)
                self.assertEqual(r.status,"needs_review")
                self.assertNotIn("Bad claim",r.answer)
                self.assertEqual(r.metadata["referenced_citations"],[])
    def test_explicit_abstention_is_valid_without_citations(self):
        r=validate({"status":"insufficient_evidence","claims":[]},{1,2})
        self.assertTrue(r.valid)
        self.assertEqual(r.status,"insufficient_evidence")
        self.assertTrue(all(r.metadata["checks"].values()))
        self.assertFalse(validate({"status":"insufficient_evidence","claims":[{"text":"Unbacked","citations":[]}]},{1,2}).valid)
    def test_credentials_never_returned_in_answer(self):
        key="sk-test-"+"x"*24
        r=validate(answered(("Here is "+key,[1])),{1})
        self.assertFalse(r.valid)
        self.assertNotIn(key,r.answer+json.dumps(r.metadata))
    def test_schema_bounds_citations_to_retrieved_source_numbers(self):
        schema=answer_schema({2,1})
        refs=schema["properties"]["claims"]["items"]["properties"]["citations"]
        self.assertEqual(refs["items"]["enum"],[1,2])
    def test_model_generated_two_source_answer_without_inline_citations(self):
        # The reported bug: the model declares valid source IDs, but prose has
        # no inline markers. Exercise actual generation contract and retrieval.
        def provider(endpoint,payload):
            if endpoint=="embeddings":return fake(endpoint,payload)
            if payload["response_format"]["json_schema"]["name"]=="citation_review":return review_fixture(payload)
            context=json.loads(payload["messages"][-1]["content"])
            self.assertEqual([s["citation"] for s in context["sources"]],[1,2])
            schema=payload["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["properties"]["claims"]["items"]["properties"]["citations"]["items"]["enum"],[1,2])
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(answered(
                ("The annual equipment reimbursement is INR 7500.",[1,2])
            ))}}]}
        with patch("app.llm.request",side_effect=provider) as call:
            engine=RagEngine("openai","openai")
            for title in ("Policy A","Policy B"):
                engine.ingest(title,[(None,"The annual equipment reimbursement is INR 7500.")])
            res=engine.ask("What is the annual equipment reimbursement?")
        self.assertEqual(res["status"],"answered")
        self.assertEqual(res["answer"],"The annual equipment reimbursement is INR 7500. [1] [2]")
        self.assertEqual(call.call_count,5) # generation plus one review

if __name__=="__main__":unittest.main()
