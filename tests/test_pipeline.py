"""Offline regression tests for page provenance, retrieval and graph decisions."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from core import agent, ingest, retriever


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "random.pdf"
        with fitz.open() as doc:
            doc.new_page().insert_text((40, 40), "Introduction")
            doc.new_page()
            doc.new_page().insert_text((40, 40), "Results")
            doc.save(self.path)

    def test_blank_page_does_not_renumber_evidence(self):
        pages = ingest.extract_text_from_pdf(self.path, "study.pdf")
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual([p.metadata for p in pages], [
            {"page": n, "source": "study.pdf", "paper_id": digest} for n in (1, 3)])
        self.assertEqual([p.page_content for p in pages], ["Introduction", "Results"])

    def test_chunk_boundaries_preserve_page_and_overlap(self):
        text = " ".join(f"term{i}" for i in range(400))
        page = Document(page_content=text, metadata={"page": 7, "paper_id": "trial"})
        chunks = ingest.chunk_documents([page])
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.metadata, page.metadata)
            self.assertLessEqual(len(chunk.page_content), ingest.CHUNK_SIZE)
        for left, right in zip(chunks, chunks[1:]):
            self.assertIn(left.page_content.split()[-1], right.page_content.split())

    def test_limits_refuse_oversized_inputs(self):
        for limit in ("MAX_PAGES", "MAX_CHARACTERS", "MAX_BYTES"):
            with self.subTest(limit=limit), patch.object(ingest, limit, 1):
                with self.assertRaises(ingest.InvalidPDF):
                    ingest.extract_text_from_pdf(self.path)
        with patch.object(ingest, "MAX_CHUNKS", 1), self.assertRaises(ingest.InvalidPDF):
            ingest.chunk_documents(ingest.extract_text_from_pdf(self.path))

    @patch("core.retriever.get_vectorstore")
    def test_retrieval_scopes_search_before_ranking(self, store):
        store.return_value.get.return_value = dict(documents=[], metadatas=[])
        retriever.retrieve_chunks("result", "paper-a", k=3)
        self.assertEqual(store.return_value.similarity_search_by_vector.call_args.kwargs["filter"],
                         {"paper_id": "paper-a"})
        retriever.retrieve_chunks("context", "paper-a", k=3)
        store.return_value.as_retriever.assert_called_once_with(
            search_kwargs={"k": 3, "filter": {"paper_id": "paper-a"}})

    @patch("core.agent.get_llm")
    @patch("core.agent.retrieve_chunks")
    def test_graph_preserves_ranking_but_deduplicates_page_list(self, retrieve, model):
        retrieve.return_value = [
            Document(page_content=t, metadata={"page": p, "paper_id": "paper-a"})
            for t, p in [("high", 5), ("medium", 2), ("low", 5)]]
        model.return_value.invoke.return_value = AIMessage(content="Grounded answer")
        result = agent.ask("Findings?", "paper-a")
        self.assertEqual(result["pages_searched"], [2, 5])
        prompt = model.return_value.invoke.call_args.args[0][-1].content
        self.assertLess(prompt.index("[Page 5]\nhigh"), prompt.index("[Page 2]\nmedium"))
        self.assertIn("Findings?", prompt)

    @patch("core.agent.get_llm")
    @patch("core.agent.retrieve_chunks", return_value=[])
    def test_no_evidence_skips_inference(self, retrieve, model):
        result = agent.ask("Findings?", "empty")
        self.assertEqual(result["pages_searched"], [])
        model.assert_not_called()

    def test_missing_page_cannot_break_other_citations(self):
        context, pages = retriever.format_context([
            Document(page_content="unknown"), Document(page_content="source", metadata={"page": 2})])
        self.assertIn("[Page ?]", context)
        self.assertEqual(pages, [2])
