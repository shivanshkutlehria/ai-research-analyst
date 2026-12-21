"""Publish the checked-out backend to the project Space, then verify the running revision."""
import os
from pathlib import Path
import subprocess
import time

import httpx
from huggingface_hub import CommitOperationAdd, HfApi

SPACE = "shivanshkutlehria/ai-research-analyst"
API = "https://shivanshkutlehria-ai-research-analyst.hf.space"
ORIGIN = "https://ai-researchanalyst.vercel.app"
FILES = (".dockerignore", "Dockerfile", "README.md", "pyproject.toml", "uv.lock",
         "requirements.txt", "main.py", "api/*.py", "core/*.py", "prompts/*.py")


def verify():
    with httpx.Client(base_url=API, timeout=20) as client:
        for path in ("/health", "/ready"):
            response = client.get(path)
            response.raise_for_status()
            print(path, response.json()["status"])
        preflight = client.options("/papers", headers={
            "Origin": ORIGIN, "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization",
        })
        if preflight.headers.get("access-control-allow-origin") != ORIGIN:
            raise RuntimeError("Vercel origin rejected")
        if client.get("/papers").status_code != 401:
            raise RuntimeError("Unexpected anonymous library response")


def main():
    hub = HfApi(token=os.environ["HF_TOKEN"])
    variables = hub.get_space_variables(SPACE)
    if not variables.get("ARCHIVE_DIR") or not variables.get("ALLOWED_ORIGINS"):
        raise RuntimeError("Configure the archive mount and origin before publishing")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = subprocess.check_output(["git", "ls-files", "--", *FILES], text=True).splitlines()
    if "api/server.py" not in paths:
        raise RuntimeError("Run this script from the repository root")
    parent = hub.space_info(SPACE).sha
    operations = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=Path(p))
                  for p in paths]
    commit = hub.create_commit(repo_id=SPACE, repo_type="space", operations=operations,
                               parent_commit=parent, commit_message=f"Release backend {revision}")
    print("Target Space revision", commit.oid, flush=True)
    for _ in range(75):
        runtime = hub.get_space_runtime(SPACE)
        if runtime.stage == "RUNNING" and runtime.raw.get("sha") == commit.oid:
            verify()
            return
        if "ERROR" in runtime.stage and runtime.raw.get("sha") == commit.oid:
            raise RuntimeError(runtime.stage)
        time.sleep(8)
    raise TimeoutError("New Space revision did not become ready within ten minutes")


if __name__ == "__main__":
    main()
