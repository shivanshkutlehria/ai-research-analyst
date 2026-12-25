from unittest import TestCase
from unittest.mock import Mock

from langchain_core.documents import Document

from core.adaptive import select
from core.hybrid import LexicalIndex, restore_appendix
from core.overview import QUESTION, TOPICS
from evaluation.hybrid import expanded


class HybridTests(TestCase):
    def test_lexical_scores_are_bounded_and_paper_local(self):
        rows = [Document(page_content=t) for t in ("study objective aim", "aim", "")]
        index = LexicalIndex(rows)
        first, second, last = index.scores("objectives")
        self.assertEqual(first, 1)
        self.assertTrue(0 < second < first)
        self.assertEqual(last, 0)
        self.assertEqual(index.scores("limitations"), [0, 0, 0])
        self.assertEqual(LexicalIndex([]).scores("methods"), [])

    def test_appendix_ends_bibliography_without_mutation(self):
        rows = [Document(page_content=t, metadata={"section": "references"}) for t in
                ("Reference to an appendix", "Appendices for a study", "Additional details")]
        self.assertEqual([d.metadata["section"] for d in restore_appendix(rows)],
                         ["references", "appendix", "appendix"])
        self.assertTrue(all(d.metadata["section"] == "references" for d in rows))

    def test_missing_section_and_source_boundary(self):
        store = Mock()
        texts = ["References and unrelated citations", "Appendix A", "We could not test generalization.",
                 "We could not evaluate the remaining studies."]
        store.get.return_value = dict(documents=texts, ids=[f"x:{i}" for i in range(4)],
            metadatas=[dict(page=i+1, paper_id="x" if i<3 else "y",
                            index_version=2, section="references") for i in range(4)])
        store.similarity_search_by_vector.return_value = []
        args = (store, "x", {"limitations": [1]}, QUESTION)
        self.assertEqual(select(*args, hybrid=False), [])
        self.assertEqual([c.metadata["page"] for c in select(*args)], [3])

    def test_two_aliases_do_not_double_count(self):
        doc = Document(page_content="two valid targets", metadata={"page": 1, "topics": [TOPICS[0]]})
        rows = expanded([doc], [(1,"two")]*4, [(1,"valid")]*4)
        self.assertEqual([r["matches"] for r in rows], [1,0,0,0])
