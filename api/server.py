import os
import logging
from collections import OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Annotated

from api.limits import guard
from core import library
from api.work import ingestion, questions
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, UUID4

load_dotenv()

os.makedirs("papers", exist_ok=True)
os.makedirs("db", exist_ok=True)

app = FastAPI(title="AI Research Analyst API")

app.middleware("http")(guard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Chat-Key", "X-Library-Key"],
)

logger = logging.getLogger(__name__)
# A random per-tab capability scopes all conversation IDs. Never log this header.
LibraryKey = Annotated[UUID4, Header(alias="X-Library-Key")]
ChatKey = Annotated[UUID4 | None, Header(alias="X-Chat-Key")]
chat_histories = OrderedDict()
in_flight = set()
MAX_CHATS = 256
CHAT_TTL = 3600


def expire_chats():
    cutoff = monotonic() - CHAT_TTL
    while chat_histories and next(iter(chat_histories.values()))[0] < cutoff:
        chat_histories.popitem(last=False)


class AskRequest(BaseModel):
    question: str = Field(max_length=4000)
    paper_id: str
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class AskResponse(BaseModel):
    answer: str
    pages_searched: list[int]
    paper_id: str


@app.get("/")
def root():
    return {"status": "AI Research Analyst API is running"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest_endpoint(library_key: LibraryKey, file: UploadFile = File(...)):
    """Upload a PDF and ingest it into the vector database."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    from core.limits import MAX_BYTES

    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds 15 MiB.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds 15 MiB.")
    return await ingestion.run(index_upload, data, Path(file.filename).name, library.owner_id(library_key))


def index_upload(data, filename, owner):
    from core.ingest import InvalidPDF, ingest_paper

    path = None
    try:
        with NamedTemporaryFile(dir="papers", suffix=".pdf", delete=False) as tmp:
            path = Path(tmp.name)
            tmp.write(data)
        paper_id = ingest_paper(str(path), source=filename)
        path.replace(Path("papers") / f"{paper_id}.pdf")
        library.register(owner, paper_id, filename)
    except InvalidPDF as exc:
        raise HTTPException(422, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Ingestion failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Could not index PDF. Check storage and embedding service.") from exc
    finally:
        if path:
            path.unlink(missing_ok=True)

    return {
        "message": "Paper ingested successfully.",
        "paper_id": paper_id,
        "filename": filename,
    }


def answer(question, paper_id, history, owner):
    if not library.owns(owner, paper_id):
        raise HTTPException(404, "Paper not found.")
    from core.agent import ask
    return ask(question, paper_id, chat_history=history)


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest, library_key: LibraryKey, chat_key: ChatKey = None):
    """Ask a question about an ingested paper."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not request.paper_id.strip():
        raise HTTPException(status_code=400, detail="paper_id is required.")


    expire_chats()
    owner = library.owner_id(library_key)
    key = (owner, chat_key, request.session_id, request.paper_id)
    if chat_key and request.session_id and key in in_flight:
        raise HTTPException(409, "Conversation is busy.")
    if chat_key and request.session_id:
        in_flight.add(key)
    history = chat_histories.get(key, (None, []))[1]
    try:
        result = await questions.run(answer, request.question, request.paper_id, history, owner)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Question failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Could not answer. Check embedding and model services.") from exc

    finally:
        in_flight.discard(key)

    # Legacy callers without a private key get stateless answers.
    if chat_key and request.session_id:
        chat_histories[key] = (monotonic(), result["chat_history"])
        chat_histories.move_to_end(key)
        if len(chat_histories) > MAX_CHATS:
            chat_histories.popitem(last=False)

    return AskResponse(
        answer=result["answer"],
        pages_searched=result["pages_searched"],
        paper_id=request.paper_id,
    )


@app.get("/papers")
def list_papers(library_key: LibraryKey):
    names = library.names_for(library.owner_id(library_key))
    return {"papers": sorted(names), "count": len(names), "names": names}


@app.delete("/chat/{session_id}")
async def clear_chat(session_id: str, library_key: LibraryKey, chat_key: ChatKey = None):
    if not chat_key:
        raise HTTPException(403, "Chat key required.")
    if any(key[:3] == (library.owner_id(library_key), chat_key, session_id) for key in in_flight):
        raise HTTPException(409, "Conversation is busy.")
    for key in list(chat_histories):
        if key[:3] == (library.owner_id(library_key), chat_key, session_id):
            del chat_histories[key]
    return {"message": "Chat history cleared."}
