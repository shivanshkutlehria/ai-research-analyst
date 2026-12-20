import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from core import agent


class HistoryTests(unittest.TestCase):
    @patch("core.agent.retrieve_chunks", return_value=[Document(page_content="facts", metadata={"page": 1})])
    @patch("core.agent.get_llm")
    def test_turns_are_unique_and_bounded(self, model, retrieve):
        model.return_value.invoke.return_value = AIMessage(content="answer")
        history = []
        for i in range(15):
            history = agent.ask(str(i), "paper", history)["chat_history"]
            self.assertEqual(len(history), min(2 * (i + 1), 20))
            self.assertEqual([m.content for m in history[::2]],
                             [str(j) for j in range(max(0, i-9), i+1)])

    @patch("core.agent.retrieve_chunks", return_value=[])
    def test_fallback_preserves_history(self, retrieve):
        history = [HumanMessage(content="question"), AIMessage(content="answer")]
        result = agent.ask("missing", "paper", history)
        self.assertEqual(history, result["chat_history"])
