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
               "evidence": [dict(source=i, passage_id=f"{chr(64+i)}1", text=t)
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
        store.get.return_value = dict(documents=[], metadatas=[])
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
        store.embeddings.embed_documents.return_value = [[1.0]] * 4
        quote = "These values are illustrative placeholders."
        text = "VIII. RESULTS\n" + quote * 5
        store.get.side_effect = [
            {"documents": [text], "metadatas": [{"paper_id": "outside", "page": 6}]},
            {"documents": [text, "X. LIMITATIONS\n" + "Small pilot. " * 16],
             "metadatas": [{"paper_id": "b", "page": p} for p in [6, 8]]},
        ]
        row = dict(topic="Findings", comparison="Both report similar results.",
                   evidence=[dict(source=i, text=quote, passage_id="B1") for i in (1, 2)])
        model.return_value.invoke.return_value.content = json.dumps({"findings": [row]})
        report = compare(QUESTION, ["a", "b"])
        self.assertEqual([s.pages_searched for s in report.sources], [[], [6, 8]])
        self.assertEqual([r.topic for r in report.findings], list(TOPICS))
        self.assertEqual(report.findings[2].comparison, "")
        self.assertEqual([e.source for e in report.findings[2].evidence], [2])
        self.assertEqual(report.findings[3].evidence, [])
        store.embeddings.embed_documents.assert_called_once()
        self.assertEqual(len(store.embeddings.embed_documents.call_args.args[0]), 4)
        model.return_value.invoke.assert_called_once()
        self.assertEqual([c.kwargs["where"] for c in store.get.call_args_list],
                         [{"paper_id": "a"}, {"paper_id": "b"}])

    def test_one_malformed_claim_does_not_erase_other_topics(self):
        texts = ["A qualitative study", "A quantitative study"]
        groups = [[Document(page_content=t, metadata={"page": 8})] for t in texts]
        entries = [dict(source=i, passage_id=f"{chr(64+i)}1", text=t) for i, t in enumerate(texts, 1)]
        rows = [dict(topic=t, comparison="Different designs", evidence=entries)
                for t in ("Objectives", "Methods", "Key findings", "Limitations")]
        rows[-1]["evidence"] = [entries[0], entries[1].copy()]
        def check():
            return validated_findings(json.dumps({"findings": rows}), groups)
        self.assertEqual([len(r.evidence) for r in check()], [2, 2, 2, 2])
        for invalid in (None, True, "A1", "B8", "B0", "B01"):
            rows[-1]["evidence"][1]["passage_id"] = invalid
            result = check()
            self.assertEqual([len(r.evidence) for r in result], [2, 2, 2, 1])
            self.assertEqual(result[-1].comparison, "")
        rows[1] = None
        self.assertEqual(len(check()), 3)

    def test_untrusted_quotes_and_quantities_are_rejected(self):
        from collections import Counter
        groups = [[Document(page_content="We enrolled 20 students.", metadata={"page": 1})]]
        for extra, claim, reason in [
            ({"excerpt": "20 students joined."}, "Students joined", "invalid_entry"),
            ({}, "We enrolled 50 students.", "unsupported_number"),
        ]:
            stats = Counter()
            entry = dict(source=1, passage_id="A1", text=claim, **extra)
            data = {"findings": [dict(topic="Methods", comparison="", evidence=[entry])]}
            self.assertEqual(validated_findings(json.dumps(data), groups, stats), [])
            self.assertEqual(stats[reason], 1)

    def test_paraphrase_resolves_to_original_passage_and_page(self):
        excerpt = "The pilot included\n20 students in the first cohort."
        groups = [[Document(page_content="Unrelated information", metadata={"page": 2}),
                   Document(page_content=excerpt, metadata={"page": 3})]]
        entry = dict(source=1, passage_id="A2", text="20 students participated.")
        row = dict(topic="Methods", comparison="", evidence=[entry])
        result = validated_findings(json.dumps({"findings": [row]}), groups)
        claim = result[0].evidence[0]
        self.assertEqual((claim.page, claim.excerpt), (3, excerpt))

    def test_retry_header_formats(self):
        from core.comparison_limits import retry_seconds
        for value in (None, "n/a", "nan"):
            self.assertEqual(retry_seconds(value), 60)
        with patch("core.comparison_limits.time.time", return_value=0):
            self.assertEqual(retry_seconds("Thu, 01 Jan 1970 00:00:12 GMT"), 12)

    @patch("core.agent.get_llm")
    def test_wrong_topic_is_removed_and_summary_withheld(self, model):
        from core.comparison import generate

        groups = [[Document(page_content="Study protocol details.", metadata={
            "page": 1, "topics": [topic]})] for topic in ("Methods", "Limitations")]
        row = dict(topic="Methods", comparison="Both used the same protocol.",
                   evidence=[dict(passage_id=pid, text="Protocol described.") for pid in ("A1", "B1")])
        model.return_value.invoke.return_value.content = json.dumps({"findings": [row]})
        result = generate([], groups, True)[1]
        self.assertEqual([e.source for e in result.evidence], [1])
        self.assertEqual(result.comparison, "")

    def test_long_copied_passage_is_disclosed_as_a_quotation(self):
        text = "Journal issue information and historical context. " * 4
        groups = [[Document(page_content=text, metadata={"page": 1})]]
        row = dict(topic="Methods", comparison="", evidence=[dict(passage_id="A1", text=text)])
        item = validated_findings(json.dumps({"findings": [row]}), groups)[0].evidence[0]
        self.assertEqual(item.presentation, "quotation")
        self.assertEqual(item.text, text.strip())
