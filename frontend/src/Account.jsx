import { useEffect, useState } from "react"
import { client } from "./auth"

export default function Account({ user, signOut }) {
  const [profile, setProfile] = useState(null)
  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")
  const meta = user.user_metadata || {}
  const name = profile?.full_name || meta.full_name || meta.name || ""
  const avatar = profile?.avatar_url || meta.avatar_url || meta.picture

  useEffect(() => {
    let active = true
    client.from("profiles").select("full_name,avatar_url").eq("id", user.id).maybeSingle()
      .then(({ data }) => { if (active && data) setProfile({ ...data, synced: true }) })
    return () => { active = false }
  }, [user.id, user.updated_at])

  async function save(event) {
    event.preventDefault()
    const full_name = new FormData(event.currentTarget).get("name").trim()
    if (!full_name) return setError("Enter your name.")
    setSaving(true)
    try {
      const { error } = await client.auth.updateUser({ data: { full_name } })
      if (error) throw error
      setProfile(current => ({ ...current, full_name, synced: false }))
      setEditing(false)
      setError("")
    } catch {
      setError("Could not save your name. Please retry.")
    } finally {
      setSaving(false)
    }
  }

  return <>
    <div className="account">
      {typeof avatar === "string" && /^https:\/\/lh\d+\.googleusercontent\.com\//.test(avatar) &&
        <img width="30" height="30" alt="" referrerPolicy="no-referrer" src={avatar} />}
      <span title={user.email}>
        <button onClick={() => setEditing(!editing)} aria-expanded={editing}>{name || "Edit profile"}</button>
        <span>{user.email}</span>
      </span>
      <button onClick={signOut}>Sign out</button>
    </div>
    {editing && <form className="edit-name" onSubmit={save}>
      <p style={{ fontSize: 12, marginBottom: 8 }}>{profile?.synced ? "Profile synced" : "Using account details"}</p>
      <label>Full name<input name="name" required maxLength={100} defaultValue={name} /></label>
      {error && <div role="alert">{error}</div>}
      <button disabled={saving}>Save name</button>
    </form>}
  </>
}
