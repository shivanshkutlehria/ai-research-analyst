import { useEffect, useState } from "react"
import { createClient } from "@supabase/supabase-js"
import App from "./App"

const url = import.meta.env.VITE_SUPABASE_URL
const key = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY
const client = url?.startsWith("https://") && key?.startsWith("sb_publishable_")
  ? createClient(url, key, { auth: { flowType: "pkce" } })
  : null
const callbackError = new URLSearchParams(location.search).has("error") ||
  new URLSearchParams(location.hash.slice(1)).has("error")

export default function Login() {
  const [session, setSession] = useState(undefined)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState(callbackError ? "Sign-in cancelled or unsuccessful. Please retry." : "")

  useEffect(() => {
    if (!client) return
    const { data } = client.auth.onAuthStateChange((event, next) => {
      setSession(next)
      if (event === "SIGNED_IN" || event === "SIGNED_OUT") setError("")
    })
    return () => data.subscription.unsubscribe()
  }, [])

  async function signIn() {
    setPending(true)
    setError("")
    try {
      const { error } = await client.auth.signInWithOAuth({
        provider: "google",
        options: {
          redirectTo: window.location.origin + "/",
          queryParams: { prompt: "select_account" },
        },
      })
      if (error) throw error
    } catch {
      setError("Could not start Google sign-in. Please retry.")
      setPending(false)
    }
  }

  async function signOut() {
    try {
      const { error } = await client.auth.signOut({ scope: "local" })
      if (error) throw error
    } catch {
      setError("Sign-out failed. Check your connection and try again.")
    }
  }

  if (session) return <>
    {error && <div role="alert">{error}</div>}
    <App key={session.user.id} account={session} signOut={signOut} />
  </>

  return <main className="login">
    <section>
      <svg width="44" height="44" viewBox="0 0 44 44" fill="none" aria-hidden="true">
        <rect width="44" height="44" rx="12" fill="#4f46e5"/>
        <g stroke="white" strokeWidth="2" strokeLinecap="round">
          <path d="M18 32h-6V11h15v5M16 16h6M16 20h3"/>
          <circle cx="26" cy="26" r="6"/><path d="m30 30 5 5"/>
        </g>
      </svg>
      <h1>Research Analyst</h1>
      <p>Sign in to upload research papers and ask questions about them.</p>
      {!client ? <p role="alert">Google sign-in has not been configured yet.</p>
        : session === undefined ? <p>Checking your session…</p>
        : <button disabled={pending} onClick={signIn}>{pending ? "Connecting…" : "Continue with Google"}</button>}
      {error && <p role="alert">{error}</p>}
      <small>Use non-confidential papers only. Sign out to switch Google accounts.</small>
    </section>
  </main>
}
