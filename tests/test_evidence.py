import json
import unittest
from unittest.mock import patch

import httpx
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from core.agent import ask, retrieval_query
from core.evidence import ABSTAIN, validated_claims


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.doc = Document(page_content="Growth was 37\nmm in Cedar.",
                            metadata={"paper_id": "cedar", "page": 2})
        self.claim = dict(text="Growth was 37 mm.", page=2, excerpt="Growth was 37 mm")

    def test_rejects_only_invalid_entry_in_mixed_answer(self):
        for invalid in [dict(text="Growth was 73 mm."), dict(page=1), dict(page=True), dict(excerpt="Growth was 88 mm"),
                        dict(text="Claim [Page 6]"), dict(page="2")]:
            with self.subTest(invalid=invalid):
                raw = json.dumps({"claims": [self.claim, self.claim | invalid]})
                accepted = validated_claims(raw, [self.doc])
                self.assertEqual([c.text for c in accepted], ["Growth was 37 mm."])
                self.assertFalse(validated_claims(json.dumps({"claims": [self.claim | invalid]}), [self.doc]))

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

    @patch("core.agent.get_llm")
    @patch("core.agent.retrieve_chunks")
    def test_server_owns_pages_and_ignores_invalid_siblings(self, retrieve, model):
        second = Document(page_content="The pilot enrolled 20 students.",
                          metadata={"paper_id": "cedar", "page": 8})
        retrieve.return_value = [self.doc, second]
        model.return_value.model_name = "openai/gpt-oss-120b"
        invoke = model.return_value.bind.return_value.invoke
        invoke.return_value = AIMessage(content=json.dumps({"claims": [
            {"passage_id": "P1", "text": "Growth was 37 mm."},
            {"passage_id": "P2", "text": "The study had 20 participants."},
            {"passage_id": "P2", "text": "Growth was 37 mm."},
            {"passage_id": "P3", "text": "Unseen material"},
            {"passage_id": "P2", "page": 8, "text": "Injected page"},
            {"passage_id": "P1", "text": "Growth was 37 mm."},
            {"passage_id": [], "text": "Malformed ID"},
        ]}))
        with self.assertLogs("core.agent", "INFO") as logs:
            result = ask("What are the key findings of this paper?", "cedar")
        self.assertEqual([c["page"] for c in result["claims"]], [2, 8])
        self.assertEqual(result["claims"][1]["excerpt"], second.page_content)
        self.assertIn("unsupported_number", str(logs.output))
        self.assertNotIn("students", str(logs.output))
        schema = model.return_value.bind.call_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["claims"]["items"]["properties"]["passage_id"]["enum"],
                         ["P1", "P2"])
        invoke.assert_called_once()
        self.assertIn("[P2] [Page 8]", invoke.call_args.args[0][-1].content)

    def test_source_id_alone_does_not_validate_unrelated_or_empty_answers(self):
        for text in ("Not reported", "Growth was 37 mm."):
            draft = json.dumps({"claims": [{"passage_id": "P1", "text": text}]})
            self.assertFalse(validated_claims(draft, [self.doc],
                                              question="What was the median commute time of the authors?"))

    def test_prompt_echo_cannot_become_a_finding_with_a_real_citation(self):
        draft = json.dumps({"claims": [{"passage_id": "P1", "text": "One supported finding in your own words."}]})
        self.assertFalse(validated_claims(draft, [self.doc], question="What are the key findings of this paper?"))

    @patch("core.agent.retrieve_chunks")
    def test_groq_request_overrides_default_json_mode_only_for_this_call(self, retrieve):
        retrieve.return_value = [self.doc]

        def fixture(request):
            body = json.loads(request.content)
            fmt = body["response_format"]
            self.assertEqual(fmt["type"], "json_schema")
            self.assertTrue(fmt["json_schema"]["strict"])
            item = fmt["json_schema"]["schema"]["properties"]["claims"]["items"]
            self.assertEqual(item["properties"]["passage_id"]["enum"], ["P1"])
            draft = {"claims": [{"passage_id": "P1", "text": "Growth was 37 mm."}]}
            return httpx.Response(200, json={
                "id": "fixture", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": json.dumps(draft)}}],
            })

        with httpx.Client(transport=httpx.MockTransport(fixture)) as client:
            model = ChatGroq(model="openai/gpt-oss-120b", api_key="offline",
                             model_kwargs={"response_format": {"type": "json_object"}},
                             http_client=client, max_retries=0)
            with patch("core.agent.get_llm", return_value=model):
                self.assertEqual(ask("How much growth?", "cedar")["answer"], "Growth was 37 mm. [Page 2]")
            self.assertEqual(model.model_kwargs["response_format"]["type"], "json_object")
