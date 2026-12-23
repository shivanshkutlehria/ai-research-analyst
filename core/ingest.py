import hashlib
from pathlib import Path
import fitz  # pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.embeddings import TimedEmbeddings as GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from core.storage import get_client
from core.config import MAX_BYTES, MAX_CHARACTERS, MAX_CHUNKS, MAX_PAGES


CHUNK_SIZE = 800
CHUNK_OVERLAP = 100




class InvalidPDF(ValueError):
    pass


def extract_text_from_pdf(pdf_path: str, source: str | None = None) -> list[Document]:
    path = Path(pdf_path)
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise InvalidPDF("PDF exceeds 15 MiB.")
    if b"%PDF-" not in data[:1024]:
        raise InvalidPDF("Expected a PDF file.")
    paper_id = hashlib.sha256(data).hexdigest()
    docs = []
    characters = 0
    try:
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise InvalidPDF("Please upload an unencrypted PDF.")
            if len(pdf) > MAX_PAGES:
                raise InvalidPDF("PDF exceeds 300 pages.")
            for number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                characters += len(text)
                if characters > MAX_CHARACTERS:
                    raise InvalidPDF("PDF contains too much text. Split the document.")
                if text:
                    docs.append(Document(page_content=text, metadata={
                        "page": number, "source": source or path.name, "paper_id": paper_id
                    }))
    except (fitz.FileDataError, RuntimeError) as exc:
        raise InvalidPDF("Cannot read this PDF.") from exc
    if not docs:
        raise InvalidPDF("No extractable text. Scanned PDFs require OCR.")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split pages into smaller overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_documents(docs)
    if len(chunks) > MAX_CHUNKS:
        raise InvalidPDF("PDF produces too many chunks. Split the document.")
    return chunks


def section_chunks(docs):
    from core.sections import clean_pages, sections

    chunks = chunk_documents(list(sections(clean_pages(docs))))
    if not chunks:
        raise InvalidPDF("No usable text after removing repeated headers.")
    for position, chunk in enumerate(chunks):
        chunk.metadata["position"] = position
    return chunks


def ingest_paper(pdf_path: str, source: str | None = None) -> str:
    docs = extract_text_from_pdf(pdf_path, source)
    paper_id = docs[0].metadata["paper_id"]
    store = Chroma(
        collection_name="papers",
        embedding_function=GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001", task_type="RETRIEVAL_DOCUMENT"
        ),
        client=get_client(),
    )
    # Preserve the original splitter for duplicate and partially indexed legacy PDFs.
    saved = store.get(where={"paper_id": paper_id}, include=["metadatas"])
    existing = set(saved["ids"])
    legacy = existing and any(m.get("index_version") != 2 for m in saved["metadatas"])
    chunks = chunk_documents(docs) if legacy else section_chunks(docs)
    ids = [f"{paper_id}:{i}" for i in range(len(chunks))]
    missing = [i for i, key in enumerate(ids) if key not in existing]
    for offset in range(0, len(missing), 64):
        batch = missing[offset:offset + 64]
        store.add_documents([chunks[i] for i in batch], ids=[ids[i] for i in batch])
    return paper_id
