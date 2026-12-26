from typing import Any, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage
from core.retriever import retrieve_chunks, format_context
from prompts.qa_prompt import QA_PROMPT
import logging
from collections import Counter
import os
import operator
import re
from core.evidence import ABSTAIN, Claim, validated_claims
from core.slots import object_schema, structured

logger = logging.getLogger(__name__)


MAX_HISTORY_MESSAGES = 20  # Ten complete question/answer pairs


# ── State schema ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question: str
    paper_id: str
    retrieved_chunks: list
    context: str
    pages_searched: list[int]
    answer: str
    claims: list[Claim]
    chat_history: Annotated[list, operator.add]  # accumulates across turns


# ── LLM setup (lazy — avoids failing import when keys are missing at boot) ─────

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        # llama-3.3-70b-versatile was removed from Groq (Aug 2026); gpt-oss-120b is the recommended replacement
        _llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}},
            timeout=25, max_retries=0,
        )
    return _llm


# ── Nodes ─────────────────────────────────────────────────────────────────────

def retrieval_query(question, history):
    # Only expand likely follow-ups, without another model call.
    if history and re.search(
        r"(?i)\b(it|its|they|their|them|this|that|those|these|he|she)\b|"
        r"^\s*(and |what about |how about |why\?|explain more|tell me more)", question
    ):
        previous = next((m.content for m in reversed(history) if isinstance(m, HumanMessage)), "")
        if previous:
            return f"{question}\nPrevious question: {previous[:400]}"
    return question


def retrieve_node(state: AgentState) -> dict[str, Any]:
    """Fetch relevant chunks from ChromaDB."""
    chunks = retrieve_chunks(
        question=retrieval_query(state["question"], state.get("chat_history", [])),
        paper_id=state.get("paper_id"),
        k=5
    )
    chunks = [c for c in chunks if type(c.metadata.get("page")) is int
              and c.metadata["page"] > 0 and c.page_content.strip()
              and (not state.get("paper_id") or c.metadata.get("paper_id") == state["paper_id"])]
    context, pages = format_context(chunks)
    return {
        "retrieved_chunks": chunks,
        "context": context,
        "pages_searched": pages
    }


def answer_node(state: AgentState) -> dict[str, Any]:
    """Generate a grounded answer using retrieved context."""
    # Build prompt
    prompt_text = QA_PROMPT.format(
        context=state["context"],
        question=state["question"]
    )

    # Include chat history for follow-up awareness
    messages = state.get("chat_history", []) + [HumanMessage(content=prompt_text)]
    chunks = state["retrieved_chunks"]
    schema = object_schema({"claims": {"type": "array", "items": object_schema({
        "passage_id": {"type": "string", "enum": [f"P{i+1}" for i in range(len(chunks))]},
        "text": {"type": "string"},
    })}})
    model = get_llm()
    options = structured(model, schema)
    response = (model.bind(**options) if options else model).invoke(messages)
    stats = Counter()
    if response.response_metadata.get("finish_reason") == "length":
        stats["truncated"] += 1
    claims = validated_claims(response.content, chunks, stats, question=state["question"])
    log = logger.warning if stats or not claims else logger.info
    log("Single-paper chunks=%d accepted=%d diagnostics=%s", len(chunks), len(claims), dict(stats))
    if not claims:
        return {"answer": ABSTAIN, "claims": []}
    answer = "\n".join(f"{c.text} [Page {c.page}]" for c in claims)

    # Append this exchange to history
    new_history = [
        HumanMessage(content=state["question"]),
        AIMessage(content=answer)
    ]

    return {
        "answer": answer,
        "claims": claims,
        "chat_history": new_history
    }


def confidence_check_node(state: AgentState) -> str:
    """Route: if no chunks retrieved, skip to a safe fallback."""
    if not state.get("retrieved_chunks"):
        return "no_results"
    return "answer"


def fallback_node(state: AgentState) -> dict[str, Any]:
    return {
        "answer": "Could not find any relevant sections in the paper for your question. Try rephrasing or check that the paper was ingested correctly."
    }


# ── Build graph ────────────────────────────────────────────────────────────────

def build_agent() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("fallback", fallback_node)

    graph.set_entry_point("retrieve")

    graph.add_conditional_edges(
        "retrieve",
        confidence_check_node,
        {
            "answer": "answer",
            "no_results": "fallback"
        }
    )

    graph.add_edge("answer", END)
    graph.add_edge("fallback", END)

    return graph.compile()


# ── Public API ─────────────────────────────────────────────────────────────────

_agent = None

def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def ask(question: str, paper_id: str = None, chat_history: list = None) -> dict:
    """
    Ask a question about an ingested paper.
    Returns dict with 'answer', 'pages_searched', 'chat_history'.
    """
    agent = get_agent()
    result = agent.invoke({
        "question": question,
        "paper_id": paper_id or "",
        "retrieved_chunks": [],
        "context": "",
        "pages_searched": [],
        "answer": "",
        "chat_history": (chat_history or [])[-MAX_HISTORY_MESSAGES:]
    })
    return {
        "answer": result["answer"],
        "claims": [c.model_dump() for c in result.get("claims", [])],
        "pages_searched": result["pages_searched"],
        "chat_history": result["chat_history"][-MAX_HISTORY_MESSAGES:]
    }