# Milestone 4 — Testing and delivery

## Run the checks

From the root with Python 3.12 and uv installed:

```bash
uv sync --locked --no-dev
uv run --no-sync python -m unittest discover -s tests -v
docker build -t analyst:test .
docker run --rm -p 127.0.0.1:7860:7860 analyst:test
```

Check http://localhost:7860/health. This container smoke test deliberately needs no keys. Readiness also checks configuration and storage. It does not contact the model providers.

From frontend with Node 24:

```bash
npm ci
npm run lint -- --max-warnings=0
npx playwright install --with-deps chromium --only-shell
npm test
npm run build
```

The Python tests use real PDFs, SQLite and Chroma with temporary directories and simulated provider calls. The browser suite runs Vite on port 4199 with simulated Supabase and API responses. It checks OAuth options, session restoration, filename disambiguation, deletion, logout and retry. Neither suite measures real answer quality. That requires labelled evidence and evaluation in Milestone 5.

## Release process

- Open a pull request. GitHub Actions tests the frontend and backend in parallel. Review both jobs before merging. For enforcement, require those checks in a main branch ruleset.
- Vercel's Git integration builds frontend on main independently. Configure VITE_API_URL, VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY in production. A direct push can reach Vercel before GitHub checks finish.
- In the Space configure ALLOWED_ORIGINS=https://ai-researchanalyst.vercel.app and ARCHIVE_DIR=/data/analyst as variables, mount the private bucket, and keep provider secrets on the Space. See the Milestone 3.5 and 3.6 guides.
- In GitHub Settings → Secrets and variables → Actions, add a repository secret named HF_TOKEN with write permission only for the target Space. Never put this token in Vite. Without it, GitHub warns and skips the release job. Run the workflow manually on main after adding the secret.
- For main, successful checks unlock a serialized release. The script checks the running Space revision, health, readiness, production CORS and anonymous access rejection. It updates allowlisted backend files only. Review removed or renamed modules separately because the script does not delete remote files.
- For manual recovery run `uv run --frozen python scripts/deploy_space.py` from a clean tested main checkout with HF_TOKEN securely injected. If a release fails inspect the GitHub job and Space build/runtime logs. Revert the offending change via a PR and deploy the known-good code. Keep the bucket intact and check archive compatibility first.

## Maintenance decisions

Storage directories are initialized when FastAPI starts so importing a module cannot create or restore production data. Configuration loads the environment once. A missing page number remains visible as unknown in context and is excluded from numeric page lists. The dependency lock removes unused LangChain umbrella, community and Tavily packages. After changing dependencies regenerate requirements.txt with `uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.txt`.
