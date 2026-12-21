# Account storage and Google account selection

Sign out in Research Analyst, then choose Continue with Google. Each new OAuth request includes prompt=select_account. Existing app sessions still resume on page reload.

## Storage

Attach a private, writable Hugging Face bucket at /data/analyst. In a new empty bucket create a file named analyst-version containing exactly the bytes `analyst-v1` without a newline. Set ARCHIVE_DIR=/data/analyst on the Space. Keep DATA_DIR on local disk. Without ARCHIVE_DIR, local development uses the original local database.

The single backend process serializes ingestion and deletion. Each membership has one ZIP named by the hashed Supabase user ID and content hash, containing a PDF, chunk text and metadata, original filename and float32 vectors. Upload success requires a bucket read-back. Identical papers have independent bucket copies and share local vectors. Deleting the last local membership removes the local PDF and vectors. Chats remain temporary.

On startup the app builds fresh local SQLite and Chroma databases from the bucket. Restoration never requests document embeddings. Keep the embedding model and dimensions compatible. Allow startup time and local space proportional to the library. Do not run concurrent writers or multiple replicas. A missing mount or invalid archive blocks startup. Inspect Space logs and repair the affected object from a known good copy before restarting. This is persistence, not a versioned backup.

Previous ephemeral uploads require re-upload. Keep the bucket private. PDFs and extracted text are stored there. Users can delete their own papers through the sidebar.

Run `python -m unittest discover -s tests` in the project environment. The restart test uses two simulated Supabase identities, real local databases and a temporary bucket directory.

## Live restart verification

A temporary startup check on Space revision f4e44eab indexed two synthetic PDFs under separate synthetic owners using the real embedding provider. On restart the PDF hashes and both 3,072-dimensional vector checksums matched, each owner had only its expected document, and retrieval returned the expected text. The check deleted its two fixtures and was removed from the final release. This storage test did not sign into two Google accounts.
