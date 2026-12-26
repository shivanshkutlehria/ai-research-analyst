from core.embeddings import TimedEmbeddings as GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from core.storage import get_client




def get_vectorstore() -> Chroma:
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type="RETRIEVAL_QUERY",
    )
    return Chroma(
        collection_name="papers",
        embedding_function=embeddings,
        client=get_client()
    )


def retrieve_chunks(question: str, paper_id: str = None, k: int = 5) -> list:
    """
    Retrieve top-k relevant chunks for a question.
    Optionally filter by paper_id to search only one paper.
    """
    vectorstore = get_vectorstore()

    from core.adaptive import intents, plan, select
    if paper_id and intents(question):
        return select(vectorstore, paper_id, plan(vectorstore, question), question, limit=k)

    search_kwargs = {"k": k}
    if paper_id:
        search_kwargs["filter"] = {"paper_id": paper_id}

    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    chunks = retriever.invoke(question)

    return chunks


def format_context(chunks: list) -> tuple[str, list[int]]:
    """
    Format chunks into a single context string for the LLM.
    Returns (context_text, list_of_page_numbers).
    """
    context_parts = []
    pages = []

    for chunk in chunks:
        page = chunk.metadata.get("page", "?")
        if type(page) is int and page > 0:
            pages.append(page)
        else:
            page = "?"
        context_parts.append(f"[P{len(context_parts)+1}] [Page {page}]\n{chunk.page_content}")

    context = "\n\n---\n\n".join(context_parts)
    return context, sorted(set(pages))


def paper_catalog() -> dict[str, str]:
    # Listing metadata should work even without provider credentials.
    store = Chroma(collection_name="papers", client=get_client(), embedding_function=None)
    metadata = store.get(include=["metadatas"])["metadatas"]
    return {m["paper_id"]: m.get("source") or m["paper_id"]
            for m in metadata if m and m.get("paper_id")}


def list_ingested_papers() -> list[str]:
    return sorted(paper_catalog())
