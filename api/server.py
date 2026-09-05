import os
import traceback
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

os.makedirs("papers", exist_ok=True)
os.makedirs("db", exist_ok=True)

app = FastAPI(title="AI Research Analyst API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

chat_histories: dict = {}


class AskRequest(BaseModel):
    question: str
    paper_id: str
    session_id: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    pages_searched: list[int]
    paper_id: str


@app.get("/")
def root():
    return {"status": "AI Research Analyst API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest_endpoint(file: UploadFile = File(...)):
    """Upload a PDF and ingest it into the vector database."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    from core.ingest import ingest_paper

    save_path = f"papers/{os.path.basename(file.filename)}"
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        paper_id = ingest_paper(save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return {
        "message": "Paper ingested successfully.",
        "paper_id": paper_id,
        "filename": file.filename,
    }


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest):
    """Ask a question about an ingested paper."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not request.paper_id.strip():
        raise HTTPException(status_code=400, detail="paper_id is required.")

    from core.agent import ask

    session_key = request.session_id or request.paper_id
    history = chat_histories.get(session_key, [])

    try:
        result = ask(
            question=request.question,
            paper_id=request.paper_id,
            chat_history=history,
        )
    except Exception as e:
        print("========== /ask ERROR ==========")
        print(f"Error: {e}")
        traceback.print_exc()
        print("================================")
        raise HTTPException(status_code=500, detail=str(e)) from e

    chat_histories[session_key] = result["chat_history"]

    return AskResponse(
        answer=result["answer"],
        pages_searched=result["pages_searched"],
        paper_id=request.paper_id,
    )


@app.get("/papers")
def list_papers():
    """List all ingested papers."""
    from core.retriever import list_ingested_papers

    papers = list_ingested_papers()
    return {"papers": papers, "count": len(papers)}


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):
    """Clear chat history for a session."""
    if session_id in chat_histories:
        del chat_histories[session_id]
    return {"message": "Chat history cleared."}
