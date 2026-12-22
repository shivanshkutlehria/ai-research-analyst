import json
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document

from core.comparison import compare, validated_findings


class ComparisonTests(TestCase):
    def test_unsupported_summary_does_not_hide_valid_excerpts(self):
        texts = ["The study took 8 weeks.", "The study took 6 weeks."]
        groups = [[Document(page_content=t, metadata={"page": 1})] for t in texts]
        row = {"topic": "Duration", "comparison": "Both lasted 90 weeks.",
               "evidence": [dict(source=i, page=1, excerpt=t, text=t)
                            for i, t in enumerate(texts, 1)]}
        result = validated_findings(json.dumps({"findings": [row]}), groups)
        self.assertEqual(result[0].comparison, "")
        self.assertEqual(len(result[0].evidence), 2)
        self.assertEqual(validated_findings("bad data", groups), [])

    @patch("core.agent.get_llm")
    @patch("core.retriever.get_vectorstore")
    def test_one_embedding_per_question_and_no_unrelated_content(self, get_store, model):
        store = get_store.return_value
        store.embeddings.embed_query.return_value = [1.0, 0.0]
        store.similarity_search_by_vector.return_value = [
            Document(page_content="Other paper", metadata={"page": 1, "paper_id": "outside"})]
        ids = ["a", "b", "c", "d"]
        report = compare("Compare methods", ids)
        store.embeddings.embed_query.assert_called_once_with("Compare methods")
        self.assertEqual([c.kwargs["filter"]["paper_id"] for c in
                          store.similarity_search_by_vector.call_args_list], ids)
        self.assertEqual(report.findings, [])
        self.assertEqual([s.pages_searched for s in report.sources], [[], [], [], []])
        model.assert_not_called()

    @patch("core.agent.get_llm")
    @patch("core.retriever.get_vectorstore")
    def test_overview_recovers_missing_sections_without_cross_paper_quotes(self, get_store, model):
        from core.overview import QUESTION, TOPICS

        store = get_store.return_value
        store.similarity_search_by_vector.return_value = [
            Document(page_content="Generic background", metadata={"page": 2, "paper_id": "b"})]
        quote = "These values are illustrative placeholders."
        text = "VIII. RESULTS\n" + quote * 5
        store.get.side_effect = [
            {"documents": [text], "metadatas": [{"paper_id": "outside", "page": 6}]},
            {"documents": [text, "X. LIMITATIONS\n" + "Small pilot. " * 16],
             "metadatas": [{"paper_id": "b", "page": p} for p in [6, 8]]},
        ]
        row = dict(topic="Findings", comparison="Both report similar results.",
                   evidence=[dict(source=i, text=quote, excerpt=quote, page=6) for i in (1, 2)])
        model.return_value.invoke.return_value.content = json.dumps({"findings": [row]})
        report = compare(QUESTION, ["a", "b"])
        self.assertEqual([s.pages_searched for s in report.sources], [[], [2, 6, 8]])
        self.assertEqual([r.topic for r in report.findings], list(TOPICS))
        self.assertEqual(report.findings[2].comparison, "")
        self.assertEqual([e.source for e in report.findings[2].evidence], [2])
        self.assertEqual(report.findings[3].evidence, [])
        store.embeddings.embed_query.assert_called_once_with(QUESTION)
        model.return_value.invoke.assert_called_once()
        self.assertEqual([c.kwargs["where"] for c in store.get.call_args_list],
                         [{"paper_id": "a"}, {"paper_id": "b"}])
