# Milestone 2 operating guide

This version changes the API contract. Deploy backend and frontend together. The older public Space does not enforce browser library keys. Avoid sending private papers until access, retention and provider terms have been reviewed.

## Run locally

Use Python 3.12, uv and Node 22.12 or newer. Copy .env.example to .env locally and configure Google and Groq. GEMINI_API_KEY is a fallback for GOOGLE_API_KEY. Use platform secrets on hosted services.

    uv sync --frozen --no-dev
    uv run --frozen uvicorn api.server:app --port 8000 --workers 1 --no-access-log

In frontend/ run npm ci and npm run dev. Set VITE_API_URL to the API origin before building with npm run build. Never use VITE_ for credentials. Set ALLOWED_ORIGINS to exact comma-separated frontend origins including scheme and port, without trailing slashes. Use HTTPS outside localhost.

## Storage and access

DATA_DIR defaults to the current directory for compatibility. The example uses ./data. On a host, point it at a writable persistent filesystem supporting SQLite locking. Mounting that filesystem and verifying a redeploy are separate deployment steps. Keep it outside the build context. Back up papers/ and db/ together with writes paused. db/ contains Chroma and library.sqlite3.

The browser stores a random UUIDv4 in localStorage per API origin. X-Library-Key is a bearer secret. Anyone with that key or the same browser profile can use the library. Clearing browser data loses access without deleting stored files. Changing frontend origin also changes the browser store. No account recovery exists. Re-upload explicitly to claim a previously unowned paper. Legacy data stays hidden from API users. The local CLI is a trusted operator tool with global index access.

Supply X-Library-Key on /papers, /ingest, /ask and /chat/{session_id}. Chat additionally uses a separate X-Chat-Key UUIDv4 per tab and a session_id. Without the chat pair, questions are stateless. Paper IDs identify content. Identical files reuse vectors, with separate owner registrations and display names. Only completed registrations grant access. Google receives chunks and questions. Groq receives selected excerpts, conversation context and questions.

## Capacity and monitoring

Use one Uvicorn worker. Quotas, worker limits and chat history are process-local. In 60 seconds each peer may make 6 uploads, 30 asks and 60 list requests. Corresponding instance limits are 20, 120 and 300. Configure trusted proxies carefully because shared proxy addresses may share quotas. POST requests require Content-Length. Also cap request bodies at the reverse proxy. Upload limits are 15 MiB, 300 pages, one million extracted characters and 2000 chunks.

One serialized ingestion worker and three question workers reject excess jobs with 503. Concurrent changes to a busy conversation return 409. Rate limits return 429 with Retry-After. Request budgets are 105 and 50 seconds for ingestion and answers respectively. A 504 stops waiting. Native calls may continue and consume capacity until completion. Check the library before retrying a timed-out upload. Embedding HTTP timeout is 15 seconds per request and Groq uses 25 seconds with no SDK retries.

GET /health checks liveness. GET /ready checks credential presence, writable storage, catalogue access and Chroma heartbeat. It does not verify key validity or spend provider quota. Match X-Request-ID to request logs for status and duration. Keep access logs and proxy logs free of credentials, raw chat IDs and document contents.

## Verification

    uv run --frozen python -m unittest discover -s tests -v
    uv lock --check
    uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.txt

Run npm run lint and npm run build in frontend/. Before launch, check provider access with a synthetic paper, verify the allowed browser origin and retest isolation and persistence after redeployment.
