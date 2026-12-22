import json
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from core.agent import ask, retrieval_query
from core.evidence import ABSTAIN, validated_claims


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.doc = Document(page_content="Growth was 37\nmm in Cedar.",
                            metadata={"paper_id": "cedar", "page": 2})
        self.claim = dict(text="Growth was 37 mm.", page=2, excerpt="Growth was 37 mm")

    def test_rejects_entire_mixed_answer(self):
        for invalid in [dict(text="Growth was 73 mm."), dict(page=1), dict(page=True), dict(excerpt="Growth was 88 mm"),
                        dict(text="Claim [Page 6]"), dict(page="2")]:
            with self.subTest(invalid=invalid):
                raw = json.dumps({"claims": [self.claim, self.claim | invalid]})
                self.assertEqual(validated_claims(raw, [self.doc]), [])

    @patch("core.agent.get_llm")
    @patch("core.agent.retrieve_chunks")
    def test_follow_up_and_quote(self, retrieve, model):
        retrieve.return_value = [self.doc]
        model.return_value.invoke.return_value = AIMessage(
            content=json.dumps({"claims": [self.claim]}))
        history = [HumanMessage(content="Describe Cedar"), AIMessage(content="Earlier answer")]
        result = ask("What was its growth?", "cedar", history)
        query = retrieve.call_args.kwargs["question"]
        self.assertIn("Describe Cedar", query)
        self.assertNotIn("Earlier answer", query)
        self.assertEqual(result["claims"][0]["excerpt"], "Growth was 37\nmm")
        self.assertEqual(result["answer"], "Growth was 37 mm. [Page 2]")
        self.assertEqual(retrieval_query("Which dataset?", history), "Which dataset?")

    @patch("core.agent.get_llm")
    @patch("core.agent.retrieve_chunks")
    def test_abstention_and_wrong_paper(self, retrieve, model):
        retrieve.return_value = [self.doc]
        self.assertFalse(ask("Growth?", "other")["claims"])
        model.assert_not_called()
        for text in ['{"claims":[]}', "unstructured [Page 9]", '{"claims": [{}]}']:
            model.return_value.invoke.return_value = AIMessage(content=text)
            result = ask("Growth?", "cedar")
            self.assertEqual(result["answer"], ABSTAIN)
            self.assertFalse(result["claims"])
            self.assertFalse(result["chat_history"])
