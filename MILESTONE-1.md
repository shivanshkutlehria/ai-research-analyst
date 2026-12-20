# Core application changes

Run the API from the repository root with Python 3.12. Provide GOOGLE_API_KEY (or GEMINI_API_KEY) and GROQ_API_KEY in the backend environment. GROQ_MODEL is optional.

```sh
uv sync --frozen
uv run --frozen uvicorn api.server:app --port 8000
```

In frontend/ run npm ci and npm run dev. The UI defaults to http://localhost:8000. Set VITE_API_URL to the updated API origin before a hosted build. Use HTTPS or localhost for crypto.randomUUID(). Deploy the updated API before the UI.

## Behaviour

- New paper IDs are SHA-256 digests of PDF bytes. Use the returned ID in CLI commands. Same bytes reuse the first indexed name, even under a new filename. Old filename IDs remain readable. No existing data is migrated.
- The shared paper catalogue still exposes documents to all callers. Use public documents only. Limits are 15 MiB and 300 pages. Scans without text need OCR.
- For conversational POST /ask, send an opaque random UUIDv4 in X-Chat-Key and a session_id in JSON. Keep the key private. Without both, requests are stateless. DELETE /chat/{session_id} uses the same header. The browser starts a fresh conversation when switching papers. Clearing removes the active server conversation.
- History retains ten complete exchanges. Up to 256 conversations are held in one process. After one hour of inactivity they expire on subsequent question requests. Restarting loses chat history.
- Background execution, persistent hosting, document ownership and rate limits remain outside Milestone 1.

## Local checks

Run uv run --frozen python -m unittest discover -s tests -v from the root. The tests use real PDF parsing, Chroma and LangGraph with offline provider substitutes. In frontend/ run npm run lint and npm run build.
