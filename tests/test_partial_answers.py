import json
from collections import Counter
from unittest import TestCase

from langchain_core.documents import Document

from core.comparison import verified_entry
from core.quantities import supported
from core.slots import decode, request


class PartialAnswers(TestCase):
    def setUp(self):
        self.rows = {"A_methods": (1, "Methods", ["A1"])}
        self.docs = [[Document(page_content="A 20-student pilot used interviews.", metadata={"page": 1})]]
        self.stats = Counter()

    def answer(self, text, detail):
        item = {"text": text, "passage_ids": ["A1"], "detail": detail}
        return decode(json.dumps({"A_methods": item}), self.rows, self.docs, self.stats, verified_entry)

    def test_optional_number_can_fail_without_discarding_independent_answer(self):
        results, _ = self.answer("The pilot used interviews.", "The sample size was 25.")
        self.assertEqual(results["A_methods"].text, "The pilot used interviews.")
        self.assertEqual(self.stats["details_dropped"], 1)
        self.assertNotIn("25", str(self.stats))

    def test_supported_detail_stays_with_citation(self):
        results, _ = self.answer("The pilot used interviews.", "The sample size was 20.")
        self.assertIn("20", results["A_methods"].text)
        self.assertEqual(self.stats["details_kept"], 1)
        _, schema = request(self.rows, self.docs, "Compare the designs", [[]])
        self.assertIn("detail", schema["properties"]["A_methods"]["required"])

    def test_unsupported_main_quantity_still_fails(self):
        results, _ = self.answer("The study had 22 participants.", "20 students.")
        self.assertFalse(results)
        self.assertEqual(self.stats["unsupported_number"], 1)

    def test_generic_non_answer_cannot_inflate_coverage(self):
        for text in ("N/A", "No evidence.", "Not specified"):
            answers, abstained = self.answer(text, "")
            self.assertFalse(answers)
            self.assertEqual(abstained, {"A_methods"})

    def test_population_equivalence_is_directional(self):
        self.assertTrue(supported("20 participants", ["A 20-student pilot"]))
        self.assertTrue(supported("A sample size of twenty", ["20 respondents"]))
        for text, evidence in [("20 students", "20 participants"), ("20 patients", "20 students"),
                               ("The sample size was 20", "20 epochs"), ("20 participants", "20% of students"),
                               ("20 students", "20 teachers"), ("20 participants", "20 years")]:
            with self.subTest(text=text, evidence=evidence):
                self.assertFalse(supported(text, [evidence]))

    def test_short_exact_source_sentence_with_bibliography_is_a_quotation(self):
        sentence = "The sensor was calibrated using the reference procedure [61]."
        self.docs[0][0].page_content = sentence + " More background follows."
        answers, _ = self.answer(sentence, "")
        self.assertEqual(answers["A_methods"].presentation, "quotation")
        for invented in ("The sensor was replaced using the reference procedure [61].",
                         "The sensor was calibrated using the reference procedure [62]."):
            self.assertFalse(self.answer(invented, "")[0])

    def test_substantial_exact_extract_is_not_a_generated_answer(self):
        sentence = "We measured the speed of the wind under controlled conditions."
        self.docs[0][0].page_content = sentence
        results, _ = self.answer(sentence, "")
        self.assertEqual(results["A_methods"].presentation, "quotation")

    def test_specific_free_form_question_rejects_an_unrelated_cited_fact(self):
        query = "What was the average annual rainfall?"
        rows = {"A_answer": (1, "Answer", ["A1"])}
        item = {"text": "The pilot used interviews.", "passage_ids": ["A1"]}
        results, _ = decode(json.dumps({"A_answer": item}), rows, self.docs, self.stats,
                            verified_entry, question=query)
        self.assertFalse(results)
        self.assertEqual(self.stats["unrelated"], 1)
        self.docs[0][0].page_content = "The average annual rainfall was 500 mm."
        item["text"] = "500 mm."
        results, _ = decode(json.dumps({"A_answer": item}), rows, self.docs, self.stats,
                            verified_entry, question=query)
        self.assertIn("A_answer", results)
