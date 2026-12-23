from unittest import TestCase
from unittest.mock import Mock

from langchain_core.documents import Document

from core.adaptive import plan, select
from core.ingest import section_chunks
from core.overview import QUESTION


def page(number, text):
    return Document(page_content=text, metadata={"paper_id": "owned", "page": number})


def fake_store(docs):
    store = Mock()
    store.get.return_value = {
        "documents": [c.page_content for c in docs],
        "metadatas": [c.metadata for c in docs],
        "ids": [f"owned:{n}" for n in range(len(docs))],
    }
    store.similarity_search_by_vector.return_value = []
    store.embeddings.embed_documents.side_effect = lambda texts: [[i] for i in range(len(texts))]
    return store


class AdaptiveTests(TestCase):
    def test_margin_cleanup_section_carry_and_abstract(self):
        docs = section_chunks(
            [
                page(
                    1,
                    "Journal Issue 2\n11\nAbstract\nThe study examines reuse.\nI. INTRODUCTION\nMotivation here.",
                ),
                page(2, "Journal Issue 2\n12\nExperimental Setup\nThe study sampled river water."),
                page(
                    3,
                    "Journal Issue 2\n13\nThe samples were filtered.\nResults\nNo difference detected.",
                ),
            ]
        )
        self.assertFalse(any("Journal" in d.page_content for d in docs))
        self.assertEqual(
            [c.metadata["section"] for c in docs],
            ["abstract", "other", "methods", "methods", "findings"],
        )
        self.assertEqual(docs[2].metadata["section_id"], docs[3].metadata["section_id"])
        store = fake_store(docs)
        q = "Show the abstract"
        hits = select(store, "owned", plan(store, q), q)
        self.assertEqual(len(hits), 1)
        self.assertNotIn("Motivation", hits[0].page_content)

    def test_separate_topic_search_and_neighbor(self):
        store = fake_store(
            [
                page(1, "Methods\nThe procedure included"),
                page(2, "a second round of interviews."),
                page(3, "References\nMethods and results from another paper."),
            ]
        )
        q = "Explain the methods"
        hits = select(store, "owned", plan(store, q), q)
        self.assertEqual([c.metadata["page"] for c in hits], [1, 2])
        store.similarity_search_by_vector.reset_mock()
        vectors = plan(store, QUESTION)
        select(store, "owned", vectors, QUESTION)
        self.assertEqual(store.similarity_search_by_vector.call_count, 4)
        for call in store.similarity_search_by_vector.call_args_list:
            self.assertEqual(call.kwargs["filter"], {"paper_id": "owned"})

    def test_fact_stops_and_missing_topic_abstains(self):
        store = fake_store(
            [
                page(1, "Methods\nThe participants were 32 students."),
                page(2, "More details about the procedure."),
            ]
        )
        q = "How many participants were included?"
        self.assertEqual(len(select(store, "owned", plan(store, q), q)), 1)
        q = "Limitations"
        self.assertEqual(select(store, "owned", plan(store, q), q), [])
