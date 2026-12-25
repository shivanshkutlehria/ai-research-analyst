from contextlib import asynccontextmanager
import json
from uuid import UUID, uuid4
from fastapi import Depends, Request
from api import auth
import logging
from collections import OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Annotated

from api.limits import guard
from api.work import ingestion, questions
from core.evidence import Claim
from core.comparison_limits import ComparisonLimited
from core.comparison import ComparisonOutputError, Report, compare
from core import archive, config, library, storage
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, UUID4


@asynccontextmanager
async def lifespan(app):
    storage.prepare_storage()
    archive.restore()
    yield


app = FastAPI(title="AI Research Analyst API", lifespan=lifespan)

app.middleware("http")(guard)


@app.middleware("http")
async def observe(request, call_next):
    started = monotonic()
    request_id = uuid4().hex
    request.state.trace_id = request_id
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error("Unhandled %s request_id=%s", type(exc).__name__, request_id)
        response = JSONResponse({"detail": "Internal service error."}, 500)
    response.headers["X-Request-ID"] = request_id
    route = request.scope.get("route")
    logging.getLogger("uvicorn.error").info(json.dumps({
        "request_id": request_id, "method": request.method,
        "route": getattr(route, "path", "unmatched"), "status": response.status_code,
        "duration_ms": round((monotonic() - started) * 1000, 1),
    }))
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # FastAPI's default errors can echo credentials and submitted values.
    return JSONResponse({"detail": "Invalid request fields or access keys."}, 422)



app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ORIGINS,
    expose_headers=["X-Request-ID", "Retry-After"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Chat-Key", "Authorization"],
)

logger = logging.getLogger(__name__)
# A random per-tab capability scopes all conversation IDs. Never log this header.
UserId = Annotated[UUID, Depends(auth.current_user)]
ChatKey = Annotated[UUID4 | None, Header(alias="X-Chat-Key")]
chat_histories = OrderedDict()
in_flight = set()
deleting = set()
MAX_CHATS = 256
CHAT_TTL = 3600


def expire_chats():
    cutoff = monotonic() - CHAT_TTL
    while chat_histories and next(iter(chat_histories.values()))[0] < cutoff:
        chat_histories.popitem(last=False)


class AskRequest(BaseModel):
    question: str = Field(max_length=4000)
    paper_id: str = Field(max_length=256)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class AskResponse(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    answer: str
    pages_searched: list[int]
    paper_id: str


@app.get("/")
def root():
    return {"status": "AI Research Analyst API is running"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
def readiness():
    """Check local dependencies without sending billable provider requests."""
    auth.settings()
    if not config.providers_configured():
        raise HTTPException(503, "Provider configuration incomplete.")
    try:
        from core.storage import get_client

        for directory in (config.DB_DIR, config.PAPERS_DIR):
            with NamedTemporaryFile(dir=directory):
                pass
        with library.catalog() as db:
            db.execute("SELECT id FROM papers LIMIT 1")
        get_client().heartbeat()
        archive.check_mount()
    except Exception as exc:
        logger.error("Readiness failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Storage unavailable.") from exc
    return {"status": "ready"}


@app.post("/ingest")
async def ingest_endpoint(user_id: UserId, file: UploadFile = File(...)):
    """Upload a PDF and ingest it into the vector database."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    from core.config import MAX_BYTES

    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds 15 MiB.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds 15 MiB.")
    return await ingestion.run(index_upload, data, Path(file.filename).name, library.owner_id(user_id))


def index_upload(data, filename, owner):
    from core.ingest import InvalidPDF, ingest_paper

    path = None
    try:
        with NamedTemporaryFile(dir=config.PAPERS_DIR, suffix=".pdf", delete=False) as tmp:
            path = Path(tmp.name)
            tmp.write(data)
        paper_id = ingest_paper(str(path), source=filename)
        path.replace(config.PAPERS_DIR / f"{paper_id}.pdf")
        archive.save(owner, paper_id, filename)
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
async def ask_endpoint(request: AskRequest, user_id: UserId, chat_key: ChatKey = None):
    """Ask a question about an ingested paper."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not request.paper_id.strip():
        raise HTTPException(status_code=400, detail="paper_id is required.")


    expire_chats()
    owner = library.owner_id(user_id)
    if (owner, request.paper_id) in deleting:
        raise HTTPException(409, "Paper is being deleted.")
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
        claims=result.get("claims", []),
        pages_searched=result["pages_searched"],
        paper_id=request.paper_id,
    )


@app.get("/papers")
def list_papers(user_id: UserId):
    names = library.names_for(library.owner_id(user_id))
    return {"papers": sorted(names), "count": len(names), "names": names}


@app.delete("/chat/{session_id}")
async def clear_chat(session_id: str, user_id: UserId, chat_key: ChatKey = None):
    if not chat_key:
        raise HTTPException(403, "Chat key required.")
    scope = (library.owner_id(user_id), chat_key, session_id)
    if any(key[:3] == scope for key in in_flight):
        raise HTTPException(409, "Conversation is busy.")
    for key in list(chat_histories):
        if key[:3] == scope:
            del chat_histories[key]
    return {"message": "Chat history cleared."}


@app.delete("/papers/{paper_id}")
async def delete_paper(paper_id: str, user_id: UserId):
    owner = library.owner_id(user_id)
    scope = (owner, paper_id)
    if scope in deleting or any((k[0], k[3]) == scope for k in in_flight):
        raise HTTPException(409, "Paper is busy. Retry shortly.")
    deleting.add(scope)
    try:
        if not await ingestion.run(library.remove, owner, paper_id):
            raise HTTPException(404, "Paper not found.")
        for key in list(chat_histories):
            if (key[0], key[3]) == scope:
                del chat_histories[key]
        return {"message": "Paper deleted."}
    finally:
        deleting.discard(scope)


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    paper_ids: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(min_length=2, max_length=4)


def compare_owned(owner, ids, question, trace_id):
    if not all(library.owns(owner, pid) for pid in ids):
        raise HTTPException(404, "Paper not found.")
    return compare(question, ids, trace_id)


@app.post("/compare", response_model=Report)
async def compare_endpoint(request: CompareRequest, user_id: UserId, http: Request):
    ids = request.paper_ids
    if len(set(ids)) != len(ids) or not request.question.strip():
        raise HTTPException(400, "Choose distinct papers and enter a question.")
    owner = library.owner_id(user_id)
    if any((owner, pid) in deleting for pid in ids):
        raise HTTPException(409, "Paper is being deleted.")
    # A unique read group participates in the existing paper deletion guard.
    group = uuid4()
    keys = {(owner, group, None, pid) for pid in ids}
    in_flight.update(keys)
    try:
        return await questions.run(compare_owned, owner, ids, request.question.strip(), http.state.trace_id)
    except HTTPException:
        raise
    except ComparisonLimited as exc:
        raise HTTPException(429, f"Groq rate limit reached. Retry in {exc.seconds} seconds.",
                            headers={"Retry-After": str(exc.seconds)}) from None
    except ComparisonOutputError:
        raise HTTPException(502, "Passages were retrieved, but the model returned no verifiable "
                                 "comparison. Try a narrower question.") from None
    except Exception as exc:
        logger.error("Comparison failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Could not compare papers. Please retry.") from exc
    finally:
        in_flight.difference_update(keys)
