# Google sign-in with Supabase

## Configure once

1. Create a free [Supabase project](https://supabase.com/dashboard). Copy its HTTPS Project URL and publishable key from Connect. No custom tables or privileged keys are required.
2. In Authentication → Providers → Google, copy the callback URL. It normally looks like `https://PROJECT_REF.supabase.co/auth/v1/callback`.
3. In [Google Auth Platform](https://console.cloud.google.com/auth/overview), configure branding, an External audience and the basic openid, profile and email scopes. Add test users while in Testing. Create a Web application OAuth client. Set JavaScript origins to `https://ai-researchanalyst.vercel.app` and, for development, `http://localhost:5173`. Set the authorized redirect URI to the exact Supabase callback from step 2.
4. Paste the Google client ID and secret into Supabase's Google provider settings, enable and save. Keep the secret there. Disable unused providers including anonymous sign-in. Publish the Google OAuth app for public access after testing.
5. In Supabase Authentication → URL Configuration set Site URL to `https://ai-researchanalyst.vercel.app`. Allow redirects to `https://ai-researchanalyst.vercel.app/` and `http://localhost:5173/`. Avoid wildcard preview domains.

## Environment

| Value | FastAPI / Hugging Face | Vite / Vercel production |
|---|---|---|
| Project URL | SUPABASE_URL | VITE_SUPABASE_URL |
| Publishable key beginning with sb_publishable_ | SUPABASE_PUBLISHABLE_KEY | VITE_SUPABASE_PUBLISHABLE_KEY |
| Vercel origin without trailing slash | ALLOWED_ORIGINS | — |
| https://shivanshkutlehria-ai-research-analyst.hf.space | — | VITE_API_URL |

Use the same Supabase project on both hosts. Keep the existing model secrets on the backend. Never use a secret or service_role key in Vite. For local development use the root .env and frontend/.env.local following the two .env.example files. Keep localhost in ALLOWED_ORIGINS locally. Run `uv sync --frozen` and `uv run uvicorn api.server:app` in the root. In frontend run `npm ci` and `npm run dev`.

## Deployment and verification

Configure both hosts before releasing. Coordinate the Space update and Vercel rebuild because old clients cannot access the new endpoints. The Space may restart when settings change. Verify /ready, then test with two Google accounts in separate profiles. Upload with A, confirm B cannot list, ask about or delete A's paper, then sign out and back in as A. Verify the library survives a page refresh.

The browser uses OAuth with PKCE and sends the Supabase access token as an Authorization Bearer header. FastAPI calls Supabase /auth/v1/user for protected operations. It derives ownership from the verified UUID. X-Chat-Key still scopes individual conversations. Health and readiness remain public. Sign-out is local to this browser and issued access tokens can remain valid until expiry.

Old browser libraries are not automatically claimed. Re-upload previous papers after sign-in. Paper storage remains ephemeral until the separate persistence milestone. Avoid confidential uploads.
