import { useEffect, useState } from "react"
import { client, home, initialFlow } from "./auth"
import App from "./App"

const titles = {
  start: "Your research library",
  login: "Welcome back",
  signup: "Create your account",
  forgot: "Forgot your password?",
  reset: "Set a new password",
}
const verify = "If this address needs verification, check your inbox. Open the link in this browser or sign in if already registered."

function Password({ confirm, creating }) {
  const [visible, setVisible] = useState(false)
  const name = confirm ? "confirm" : "password"
  const label = confirm ? "Confirm password" : "Password"
  return <div>
    <label htmlFor={name}>{label}</label>
    <div className="secret">
      <input id={name} name={name} type={visible ? "text" : "password"} required
        autoComplete={creating ? "new-password" : "current-password"} />
      <button type="button" aria-label={(visible ? "Hide " : "Show ") + label.toLowerCase()}
        onClick={() => setVisible(!visible)}>{visible ? "Hide" : "Show"}</button>
    </div>
  </div>
}

export default function Login() {
  const [session, setSession] = useState(undefined)
  const [mode, setMode] = useState("start")
  const [pending, setPending] = useState(false)
  const [error, setError] = useState("")
  const [notice, setNotice] = useState("")
  const [email, setEmail] = useState("")
  const creating = mode === "signup" || mode === "reset"

  useEffect(() => {
    if (!client) return
    let active = true
    let subscription
    initialFlow.then(flow => {
      if (!active) return
      if (flow.error) setError(flow.error)
      subscription = client.auth.onAuthStateChange((event, next) => {
        setSession(next)
        const resetUser = sessionStorage.getItem("analyst-reset-user")
        if (resetUser && next?.user.id === resetUser) setMode("reset")
        else if (resetUser || event === "SIGNED_OUT") {
          sessionStorage.removeItem("analyst-reset-user")
          setMode("start")
          if (!next && resetUser && event !== "SIGNED_OUT") setError("Your reset session expired. Request another link.")
        }
        if (event === "SIGNED_IN" || event === "SIGNED_OUT") setError("")
      }).data.subscription
    })
    return () => { active = false; subscription?.unsubscribe() }
  }, [])

  function go(next, message = "") {
    setMode(next)
    setError("")
    setNotice(message)
  }

  async function signOut() {
    const { error } = await client.auth.signOut({ scope: "local" })
    if (error) throw error
    setEmail("")
    go("start")
  }

  async function run(action) {
    if (pending) return
    setPending(true)
    setError("")
    setNotice("")
    try {
      await action()
    } catch (err) {
      if (err.status === 429) setError("Too many attempts. Wait a few minutes and try again.")
      else if (err.code === "invalid_credentials") setError("Incorrect email or password.")
      else if (err.code === "email_not_confirmed") setError("Verify your email before signing in.")
      else if (err.code === "weak_password") setError("Choose a stronger password.")
      else if (err.code === "same_password") setError("Choose a different password.")
      else if (err.code === "user_already_exists") go("login", verify)
      else if (mode === "reset") setError("Could not reset your password. Request a fresh link and try again.")
      else setError("Could not complete your request. Check your connection and try again.")
    } finally {
      setPending(false)
    }
  }

  async function google() {
    sessionStorage.setItem("workspace-return", location.pathname)
    const { error } = await client.auth.signInWithOAuth({
      provider: "google", options: { redirectTo: home, queryParams: { prompt: "select_account" } },
    })
    if (error) throw error
  }

  function submit(event) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    const password = fields.get("password")
    const name = fields.get("name")?.trim()
    const address = email.trim()
    setNotice("")
    if (mode === "signup" && !name) return setError("Enter your full name.")
    if (creating && password.length < 8) return setError("Use at least 8 characters.")
    if (creating && password !== fields.get("confirm")) return setError("Passwords do not match.")
    run(async () => {
      if (mode === "forgot") {
        const { error } = await client.auth.resetPasswordForEmail(address, { redirectTo: home + "?reset=1" })
        if (error) throw error
        go("login", "If the account exists, open the reset email in this browser.")
      } else if (mode === "reset") {
        const { error } = await client.auth.updateUser({ password })
        if (error) throw error
        await signOut()
        go("login", "Password updated. Sign in with your new password.")
      } else if (mode === "signup") {
        const { data, error } = await client.auth.signUp({
          email: address, password, options: { data: { full_name: name }, emailRedirectTo: home },
        })
        if (error) throw error
        if (!data.session) go("login", verify)
      } else {
        const { error } = await client.auth.signInWithPassword({ email: address, password })
        if (error) throw error
      }
    })
  }

  if (session && mode !== "reset") return <>
    {error && <div role="alert">{error}</div>}
    <App key={session.user.id} account={session} signOut={() => run(signOut)} />
  </>

  return <main className="login">
    <section>
      <header><span aria-hidden="true">▤</span> Research Analyst</header>
      <h1>{titles[mode]}</h1>
      {!client ? <p role="alert">Authentication is not configured.</p>
        : session === undefined ? <p>Checking your session…</p>
        : <fieldset disabled={pending} aria-busy={pending}>
          {mode === "start" && <p>Ask questions about a paper and check each answer against the original passages.</p>}
          {["start", "login", "signup"].includes(mode) && <>
            <button className="google" onClick={() => run(google)}>
              <b aria-hidden="true">G</b> Continue with Google
            </button>
            <div className="divider">or use email</div>
          </>}
          {mode === "start" ? <button className="primary" onClick={() => go("login")}>Sign up or login</button>
            : <form key={mode} onSubmit={submit}>
              {mode === "forgot" && <p>Enter your email to request a password reset link.</p>}
              {mode === "signup" && <label>Full name<input required name="name" maxLength={100} autoComplete="name" /></label>}
              {mode !== "reset" && <label>Email address<input type="email" name="email" autoComplete="email" required
                value={email} onChange={e => setEmail(e.target.value)} /></label>}
              {mode !== "forgot" && <Password creating={creating} />}
              {creating && <><small>Use at least 8 characters.</small><Password creating confirm /></>}
              {mode === "login" && <button type="button" onClick={() => go("forgot")}>Forgot password?</button>}
              <button className="primary">{pending ? "Please wait…" :
                { login: "Sign in", signup: "Create account", forgot: "Send reset link", reset: "Update password" }[mode]}</button>
              {mode === "login" && <button type="button" onClick={() => go("signup")}>New here? Create account</button>}
              {mode === "signup" && <button type="button" onClick={() => go("login")}>Already registered? Sign in</button>}
              {mode === "forgot" && <button type="button" onClick={() => go("login")}>Back to sign in</button>}
              {mode === "reset" && <button type="button" onClick={() => run(signOut)}>Cancel and sign out</button>}
            </form>}
        </fieldset>}
      {error && <p role="alert">{error}</p>}
      {(notice || pending) && <p role="status">{pending ? "Connecting…" : notice}</p>}
      <footer>Use non-confidential papers only.</footer>
    </section>
  </main>
}
