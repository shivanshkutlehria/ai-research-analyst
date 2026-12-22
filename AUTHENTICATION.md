# Research Analyst authentication upgrade

## Activate in the existing Supabase project

1. In Authentication → Providers, keep Google, Email, new registrations and email confirmation enabled. Set minimum password length to at least 8 in Supabase too. Configure custom SMTP for delivery to public users and test both email templates. The built-in sender can restrict recipients to project team members.
2. In Authentication → URL Configuration, set the Site URL to https://ai-researchanalyst.vercel.app/ and allow these exact application redirects.

   - https://ai-researchanalyst.vercel.app/
   - https://ai-researchanalyst.vercel.app/?reset=1
   - http://localhost:5173/
   - http://localhost:5173/?reset=1

   Google Cloud should still use the callback displayed by Supabase, https://YOUR_PROJECT_REF.supabase.co/auth/v1/callback. Preserve the default ConfirmationURL link in both Supabase email templates. Open links in the same browser profile that requested them. The PKCE verifier is stored there.

3. Check the project SQL Editor before applying a migration. The public API reported PGRST205 for profiles. Only an administrator can confirm the underlying schema.

       select to_regclass('public.profiles');
       select tgname from pg_trigger where tgrelid='auth.users'::regclass and not tgisinternal;

   If the table is absent and no conflicting trigger exists, run [the entire migration](supabase/migrations/202612220001_profiles.sql) once in the SQL Editor. If there is an existing profile system, reconcile it first. The script deliberately fails on an existing table. It backfills existing users and copies Auth updates via a trigger. An error in an Auth trigger can block signups, so test on staging before release.

4. Keep the existing VITE_SUPABASE_URL, VITE_SUPABASE_PUBLISHABLE_KEY and VITE_API_URL on Vercel. FastAPI needs the same SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY without VITE_. No service role key is required. Deploy the backend before enabling email login on the frontend, since the previous backend rejected email identities.

## How it works

- frontend/src/Login.jsx offers Google immediately and a shared email entry with login, registration and recovery. Passwords go only to Supabase Auth. Duplicate registrations get a neutral confirmation to avoid revealing account existence.
- frontend/src/auth.js configures one Supabase client, exchanges each redirect code once and removes it from the address bar. Supabase handles storage and token refresh. A per-tab marker preserves the reset screen through reload. There is no additional Remember Me toggle. Sign out on shared devices.
- frontend/src/Account.jsx loads the signed-in profile and falls back to Auth metadata. Click the name or Edit profile to change the full name. The Auth trigger synchronizes that change. Avatar and name are display data only. App.jsx mounts this account control.
- api/auth.py verifies bearer tokens with Supabase and accepts Google or confirmed email identities. api/limits.py gives provider-neutral errors. Research access depends on the stable user UUID. Equal names or email strings never grant access. Only a shared Supabase UUID yields the same library.
- RLS protects profile reads. Writes happen through Auth. Paper ownership remains enforced by FastAPI and SQLite. PDF and vector archives stay in the existing private bucket. Chat history remains temporary and scoped to an account, tab, session and paper.

## Verification

Run the existing Python suite including tests/test_api.py, then run npm test in frontend for tests/auth.spec.js and tests/library.spec.js. These use simulated authentication. Verify real email delivery, Google consent, duplicate signup, link expiry and password replacement separately on staging. Confirm the old password fails. Sign in as two different users, verify profile visibility and attempt to list, ask about and delete a paper owned only by the other user. Check that logout followed by refresh leaves the library inaccessible.
