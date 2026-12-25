---
title: AI Research Analyst
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
# AI Research Analyst

[Open the application](https://ai-researchanalyst.vercel.app/) · [API readiness](https://shivanshkutlehria-ai-research-analyst.hf.space/ready)

Sign in with Google, upload a text-based PDF and ask questions about one selected paper or [compare two to four papers](MILESTONE-7.md). The sidebar supports deletion. PDFs are limited to 15 MiB and 300 pages. Scanned documents require OCR before upload.

FastAPI verifies the Supabase user and checks ownership before retrieval. PyMuPDF extracts text by page. Gemini embeds overlapping chunks, ChromaDB retrieves matching passages, and LangGraph routes to Groq or a fallback when nothing is retrieved. The displayed page list identifies retrieved pages. Check cited claims against the original paper.

The single backend process restores account libraries from a private Hugging Face bucket into SQLite and ChromaDB. Chats are temporary. Use non-confidential papers. Google processes text for embeddings and Groq receives the question and retrieved context.

## Local setup

Use Python 3.12, uv and Node 24. Copy `.env.example` to `.env` and `frontend/.env.example` to `frontend/.env.local`. Follow [Google and Supabase setup](MILESTONE-3.5.md). Keep ARCHIVE_DIR empty locally unless using a dedicated [test bucket](MILESTONE-3.6.md). Never point a second writer at production.

From the repository root run `uv sync --locked` and `uv run uvicorn api.server:app --port 8000`. In another terminal run `cd frontend`, `npm ci` and `npm run dev`. Open http://localhost:5173. The CLI in main.py is a separate local utility without web account isolation.

## Testing and delivery

[View CI checks and Hugging Face releases on GitHub Actions](https://github.com/shivanshkutlehria/ai-research-analyst/actions/workflows/ci.yml)

See [Milestone 4](MILESTONE-4.md) for checks, deployment secrets and recovery. The original milestone notes describe earlier releases. The web API now requires a Supabase bearer token for paper and chat operations.

[Milestone 5 · Retrieval benchmark and answer review](MILESTONE-5.md)

[Milestone 8.2 · Multi-paper RAG evaluation and performance benchmarking](MILESTONE-8.2.md)

[Milestone 8.3 · Hybrid retrieval and matched comparison](MILESTONE-8.3.md)
