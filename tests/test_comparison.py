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
