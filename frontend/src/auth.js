import { createClient } from "@supabase/supabase-js"

const url = import.meta.env.VITE_SUPABASE_URL
const key = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY
export const client = url?.startsWith("https://") && key?.startsWith("sb_publishable_")
  ? createClient(url, key, { auth: { flowType: "pkce", detectSessionInUrl: false } })
  : null
export const home = location.origin + "/"

// Exchange the single-use code once, even when StrictMode remounts the screen.
async function callback() {
  const params = new URLSearchParams(location.search)
  const code = params.get("code")
  const failed = params.has("error") || new URLSearchParams(location.hash.slice(1)).has("error")
  if (!code && !failed && !params.has("reset")) return {}
  const target = sessionStorage.getItem("workspace-return")
  sessionStorage.removeItem("workspace-return")
  history.replaceState(null, "", target === "/compare" ? "/compare" : "/")
  const invalid = { error: "This link expired or sign-in was cancelled. Try again in the browser where you started." }
  if (!client || failed || !code) return invalid
  try {
    const { data, error } = await client.auth.exchangeCodeForSession(code, {
      flowId: params.get("sb_flow_id") || undefined,
    })
    if (error || !data.session) return invalid
    if (data.redirectType === "recovery") {
      sessionStorage.setItem("analyst-reset-user", data.session.user.id)
    } else {
      sessionStorage.removeItem("analyst-reset-user")
    }
    return {}
  } catch {
    return invalid
  }
}

export const initialFlow = callback()
