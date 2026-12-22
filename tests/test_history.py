import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from core import agent


class HistoryTests(unittest.TestCase):
    @patch("core.agent.retrieve_chunks", return_value=[Document(page_content="facts in paper", metadata={"page": 1, "paper_id": "paper"})])
    @patch("core.agent.get_llm")
    def test_turns_are_unique_and_bounded(self, model, retrieve):
        model.return_value.invoke.return_value = AIMessage(content='{"claims":[{"text":"Facts","page":1,"excerpt":"facts in paper"}]}')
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


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_does_not_free_capacity_early(self):
        from threading import Event
        from fastapi import HTTPException
        from api.work import Workers

        stop = Event()
        workers = Workers(1, 0.05)
        try:
            with self.assertRaises(HTTPException) as deadline:
                await workers.run(stop.wait, 3)
            self.assertEqual(deadline.exception.status_code, 504)
            with self.assertRaises(HTTPException) as busy:
                await workers.run(stop.wait, 3)
            self.assertEqual(busy.exception.status_code, 503)
        finally:
            stop.set()
            workers.pool.shutdown()
