import { useWorkspace } from "./useWorkspace"
import Comparison from "./Comparison"
import Account from "./Account"
import { useState, useRef, useEffect, useEffectEvent } from "react"
import { Toast } from "./Toast"
import { useToast } from "./useToast"
import axios from "axios"

const API = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "")


function SkeletonMessage() {
  return (
    <div style={{ display: "flex", justifyContent: "flex-start" }}>
      <div style={{
        background: "#fff", border: "1px solid #e8e8e8",
        borderRadius: "4px 16px 16px 16px", padding: "12px 16px",
        width: 340
      }}>
        <div style={{
          height: 12, borderRadius: 6, background: "linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%)",
          backgroundSize: "200% 100%", animation: "shimmer 1.4s infinite",
          marginBottom: 8, width: "90%"
        }} />
        <div style={{
          height: 12, borderRadius: 6, background: "linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%)",
          backgroundSize: "200% 100%", animation: "shimmer 1.4s infinite",
          marginBottom: 8, width: "75%"
        }} />
        <div style={{
          height: 12, borderRadius: 6, background: "linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%)",
          backgroundSize: "200% 100%", animation: "shimmer 1.4s infinite",
          width: "55%"
        }} />
      </div>
    </div>
  )
}

function EmptyNoPaper() {
  return (
    <div style={{ textAlign: "center", marginTop: 80, padding: "0 2rem" }}>
      <div style={{
        width: 64, height: 64, borderRadius: "50%", background: "#f0f0ff",
        display: "flex", alignItems: "center", justifyContent: "center",
        margin: "0 auto 16px", fontSize: 28
      }}>📚</div>
      <div style={{ fontSize: 15, fontWeight: 600, color: "#1a1a2e", marginBottom: 6 }}>
        No paper selected
      </div>
      <div style={{ fontSize: 13, color: "#888", lineHeight: 1.6 }}>
        Upload a PDF from the sidebar<br />or select an already ingested paper
      </div>
      <div style={{
        marginTop: 20, display: "inline-flex", alignItems: "center", gap: 6,
        background: "#eeecff", color: "#4f46e5", borderRadius: 99,
        padding: "6px 14px", fontSize: 12, fontWeight: 500
      }}>
        ← drag a PDF into the sidebar
      </div>
    </div>
  )
}

function EmptyPaperReady({ paperName, onClick }) {
  const suggestions = [
    "What methodology did the authors use?",
    "What are the key findings of this paper?",
    "What limitations did the authors acknowledge?",
    "What dataset was used for experiments?",
  ]
  return (
    <div style={{ textAlign: "center", marginTop: 60, padding: "0 2rem" }}>
      <div style={{
        width: 64, height: 64, borderRadius: "50%", background: "#f0fdf4",
        display: "flex", alignItems: "center", justifyContent: "center",
        margin: "0 auto 16px", fontSize: 28
      }}>🔍</div>
      <div style={{ fontSize: 15, fontWeight: 600, color: "#1a1a2e", marginBottom: 4 }}>
        Ready to answer questions
      </div>
      <div style={{ fontSize: 13, color: "#888", marginBottom: 20 }}>
        Searching inside <span style={{ fontWeight: 600, color: "#4f46e5" }}>{paperName}</span>
      </div>
      <div style={{ fontSize: 12, color: "#aaa", marginBottom: 10, fontWeight: 500 }}>
        Try asking:
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 6, alignItems: "center" }}>
        {suggestions.map((s, i) => (
          <SuggestionChip key={i} text={s} onClick={onClick} />
        ))}
      </div>
    </div>
  )
}

function SuggestionChip({ text, onClick }) {
  const [hovered, setHovered] = useState(false)
  return (
    <div
      onClick={() => onClick && onClick(text)}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      style={{
        background: hovered ? "#eeecff" : "#fafafa",
        border: `1px solid ${hovered ? "#c7c3ff" : "#e8e8e8"}`,
        borderRadius: 99, padding: "6px 16px", fontSize: 12,
        color: hovered ? "#4f46e5" : "#555",
        cursor: onClick ? "pointer" : "default",
        transition: "all 0.15s", maxWidth: 340
      }}>
      {text}
    </div>
  )
}

export default function App({ account, signOut }) {
  const libraryHeaders = { Authorization: `Bearer ${account.access_token}` }
  const { toast, showToast, hideToast } = useToast()
  const [papers, setPapers] = useState([])
  const { comparing, navigate, follow, libraryOpen, setLibraryOpen } = useWorkspace()
  const [selectedPaper, setSelectedPaper] = useState(null)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState("")
  const [uploading, setUploading] = useState(false)
  const [asking, setAsking] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [loadingPapers, setLoadingPapers] = useState(true)
  const [names, setNames] = useState({})
  const [listError, setListError] = useState(false)
  const [chatKey] = useState(() => crypto.randomUUID())
  const [session, setSession] = useState(() => crypto.randomUUID())
  const [clearing, setClearing] = useState(false)
  const [deleting, setDeleting] = useState(null)
  const busy = asking || uploading || clearing || deleting !== null
  const headers = { ...libraryHeaders, "X-Chat-Key": chatKey }
  const listVersion = useRef(0)
  const fileRef = useRef()
  const bottomRef = useRef()

  const loadLibrary = useEffectEvent(() => fetchPapers())
  useEffect(() => { loadLibrary() }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages, asking, comparing])

  const filenameCounts = new Map()
  for (const id of papers) {
    const name = names[id]
    if (name) filenameCounts.set(name, (filenameCounts.get(name) || 0) + 1)
  }

  function label(id) {
    const name = names[id] || "Untitled paper"
    return filenameCounts.get(name) > 1 ? name + " · " + id.slice(0, 8) : name
  }

  function selectPaper(id) {
    setSession(crypto.randomUUID())
    setSelectedPaper(id)
    setMessages([])
    setQuestion("")
  }

  async function deletePaper(id) {
    if (busy || !window.confirm(`Delete “${label(id)}” and its chats from this library? This cannot be undone.`)) return
    setDeleting(id)
    try {
      await axios.delete(API + "/papers/" + encodeURIComponent(id), {
        headers: libraryHeaders, timeout: 30000
      })
      setPapers(current => current.filter(p => p !== id))
      if (selectedPaper === id) selectPaper(null)
      showToast("Paper deleted")
    } catch (error) {
      if (error.response?.status === 404) {
        if (selectedPaper === id) selectPaper(null)
        await fetchPapers()
      }
      showToast(error.response?.data?.detail || "Could not delete paper. Please retry.", "error")
    } finally {
      setDeleting(null)
    }
  }

  async function clearChat() {
    setClearing(true)
    try {
      await axios.delete(API + "/chat/" + session, { headers, timeout: 30000 })
      selectPaper(selectedPaper)
    } catch {
      showToast("Chat could not be cleared. Please retry.", "error")
    } finally {
      setClearing(false)
    }
  }

  async function fetchPapers() {
    const version = ++listVersion.current
    setLoadingPapers(true)
    try {
      await axios.get(API + "/ready", { timeout: 45000 })
      const res = await axios.get(API + "/papers", { headers: libraryHeaders, timeout: 45000 })
      if (version !== listVersion.current) return
      setPapers(res.data.papers)
      setNames(res.data.names || {})
      setListError(false)
    } catch {
      if (version === listVersion.current) setListError(true)
    } finally {
      if (version === listVersion.current) setLoadingPapers(false)
    }
  }

  async function uploadPaper(file) {
    if (loadingPapers || listError || busy || !file) return
    if (!file.name.toLowerCase().endsWith(".pdf") || file.size > 15 * 1024 * 1024) {
      showToast("Choose a PDF up to 15 MiB.", "error")
      return
    }
    setUploading(true)
    const form = new FormData()
    form.append("file", file)
    try {
      const { data } = await axios.post(API + "/ingest", form, { headers: libraryHeaders, timeout: 120000 })
      await fetchPapers()
      if (!comparing) selectPaper(data.paper_id)
      setLibraryOpen(false)
      showToast(data.filename + " indexed successfully")
    } catch (error) {
      const detail = error.response?.data?.detail
      showToast(typeof detail === "string" ? detail : "Upload failed. Please retry.", "error")
    } finally {
      setUploading(false)
    }
  }

  async function sendQuestion(q) {
    const text = (q || question).trim()
    if (!text || !selectedPaper || busy) return
    setQuestion("")
    setMessages(prev => [...prev, { role: "user", text }])
    setAsking(true)
    try {
      const { data } = await axios.post(API + "/ask", {
        question: text, paper_id: selectedPaper, session_id: session
      }, { headers, timeout: 60000 })
      if (data.paper_id !== selectedPaper) throw new Error("Unexpected paper")
      setMessages(prev => [...prev, {
        role: "agent", text: data.answer, pages: data.pages_searched, claims: data.claims
      }])
    } catch (error) {
      setQuestion(text)
      setMessages(prev => prev.slice(0, -1))
      const detail = error.response?.data?.detail
      showToast(typeof detail === "string" ? detail : "Question failed. Please retry.", "error")
    } finally {
      setAsking(false)
    }
  }

  function handleDrop(e) {
    e.preventDefault()
    setDragOver(false)
    uploadPaper(e.dataTransfer.files[0])
  }

  return (
    <>
      <style>{`
        @keyframes slideUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
        @keyframes shimmer {
          0% { background-position: 200% 0; }
          100% { background-position: -200% 0; }
        }
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(6px); }
          to { opacity: 1; transform: translateY(0); }
        }
        .msg-animate { animation: fadeIn 0.2s ease; }
        textarea:focus { outline: none; border-color: #a5a0ff !important; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #e0e0e0; border-radius: 99px; }
      `}</style>

      <div className="workspace" style={{
        display: "flex", height: "100dvh", fontFamily: "Inter, sans-serif",
        background: "#f8f9fa", color: "#1a1a2e"
      }}>

        <aside className="workspace-sidebar">
          <div className="brand">Research Analyst
            <button className="library-toggle" aria-expanded={libraryOpen} aria-controls="library"
              onClick={() => setLibraryOpen(!libraryOpen)}>{libraryOpen ? "Close" : "Library"}</button>
          </div>
          <nav aria-label="Workspaces">
            <a href="/analysis" onClick={follow} aria-current={!comparing ? "page" : undefined}>Paper Analysis</a>
            <a href="/compare" onClick={follow} aria-current={comparing ? "page" : undefined}>Paper Comparison</a>
          </nav>
          <div id="library" className={libraryOpen ? "library open" : "library"}>
          <Account user={account.user} signOut={signOut} />

          {/* Upload */}
          <div
            onClick={() => !loadingPapers && !listError && !busy && fileRef.current.click()}
            onDragOver={e => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            style={{
              border: `2px dashed ${dragOver ? "#4f46e5" : uploading ? "#a5a0ff" : "#d0d0d0"}`,
              borderRadius: 10, padding: "1.25rem 1rem", textAlign: "center",
              cursor: uploading ? "not-allowed" : "pointer", marginBottom: 20,
              transition: "all 0.2s", background: dragOver ? "#f0f0ff" : "#fafafa"
            }}>
            {uploading ? (
              <>
                <div style={{ fontSize: 22, marginBottom: 6 }}>⏳</div>
                <div style={{ fontSize: 12, color: "#4f46e5", fontWeight: 500 }}>
                  Ingesting paper...
                </div>
                <div style={{ fontSize: 11, color: "#aaa", marginTop: 2 }}>
                  This may take a moment
                </div>
              </>
            ) : (
              <>
                <div style={{ fontSize: 24, marginBottom: 6 }}>📄</div>
                <div style={{ fontSize: 12, color: "#555", fontWeight: 500 }}>
                  {listError ? "Uploads paused" : loadingPapers ? "Checking API…" : "Drop PDF here"}
                </div>
                <div style={{ fontSize: 11, color: "#aaa", marginTop: 2 }}>
                  or click to browse
                </div>
              </>
            )}
          </div>
          <input
            ref={fileRef} type="file" accept=".pdf" style={{ display: "none" }}
            onChange={e => { uploadPaper(e.target.files[0]); e.target.value = "" }}
          />

          {/* Papers list */}
          <div style={{
            fontSize: 11, fontWeight: 600, color: "#aaa",
            letterSpacing: 1, marginBottom: 8, textTransform: "uppercase"
          }}>
            Papers ({papers.length})
          </div>

          <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 4 }}>
            {loadingPapers ? (
              [1, 2, 3].map(i => (
                <div key={i} style={{
                  height: 36, borderRadius: 8,
                  background: "linear-gradient(90deg, #f0f0f0 25%, #e8e8e8 50%, #f0f0f0 75%)",
                  backgroundSize: "200% 100%", animation: "shimmer 1.4s infinite"
                }} />
              ))
            ) : listError ? (
              <button onClick={fetchPapers}>API unavailable. Retry</button>
            ) : papers.length === 0 ? (
              <div style={{ fontSize: 12, color: "#bbb", textAlign: "center", marginTop: 16 }}>
                No papers in your library yet
              </div>
            ) : (
              papers.map(p => (
                <div
                  key={p}
                  style={{
                    display: "flex", alignItems: "center", borderRadius: 8,
                    fontSize: 13, fontWeight: !comparing && selectedPaper === p ? 600 : 400,
                    background: !comparing && selectedPaper === p ? "#eeecff" : "transparent",
                    color: !comparing && selectedPaper === p ? "#4f46e5" : "#444",
                    border: !comparing && selectedPaper === p ? "1px solid #c7c3ff" : "1px solid transparent",
                    transition: "all 0.15s", wordBreak: "break-all"
                  }}>
                  <button disabled={busy} onClick={() => {
                    if (p !== selectedPaper) selectPaper(p)
                    navigate("/analysis")
                  }}
                    style={{ flex: 1, minWidth: 0, padding: "10px 8px", background: "none", border: 0,
                      textAlign: "left", color: "inherit", font: "inherit", cursor: "pointer", overflowWrap: "anywhere" }}>
                    📄 {label(p)}
                  </button>
                  <button disabled={busy} aria-label={`Delete ${label(p)}`} title="Delete paper"
                    onClick={() => deletePaper(p)}
                    style={{ background: "none", border: 0, padding: 9, color: "#b42335",
                      cursor: busy ? "default" : "pointer", opacity: busy ? 0.5 : 1 }}>
                    {deleting === p ? "…" : (
                      <svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none"
                        stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7" />
                      </svg>
                    )}
                  </button>
                </div>
              ))
            )}
          </div>
          </div>
        </aside>

        {comparing ? <Comparison papers={papers} initial={selectedPaper}
          label={label} api={API} headers={libraryHeaders} loading={loadingPapers}
          unavailable={listError} retry={fetchPapers} key={papers.join(",")} />
          : <main className="analysis-screen">
          {/* Header */}
          <div style={{
            padding: "1rem 1.5rem", background: "#fff",
            borderBottom: "1px solid #e8e8e8",
            display: "flex", alignItems: "center", justifyContent: "space-between"
          }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: 15 }}>
                {selectedPaper ? `📄 ${label(selectedPaper)}` : "Select a paper"}
              </div>
              <div style={{ fontSize: 12, color: "#888" }}>
                {selectedPaper
                  ? "Answers grounded strictly in the paper — with page citations"
                  : "Upload a PDF or pick an existing paper from the sidebar"}
              </div>
            </div>
            {selectedPaper && messages.length > 0 && (
              <button
                disabled={busy} onClick={clearChat}
                style={{
                  fontSize: 12, color: "#888", background: "none",
                  border: "1px solid #e8e8e8", borderRadius: 8,
                  padding: "5px 12px", cursor: "pointer"
                }}>
                Clear chat
              </button>
            )}
          </div>

          {/* Messages */}
          <div style={{
            flex: 1, overflowY: "auto", padding: "1.5rem",
            display: "flex", flexDirection: "column", gap: 16
          }}>
            {messages.length === 0 && !selectedPaper && <EmptyNoPaper />}
            {messages.length === 0 && selectedPaper && (
              <EmptyPaperReady
                paperName={label(selectedPaper)}
                onClick={text => sendQuestion(text)}
              />
            )}

            {messages.map((msg, i) => (
              <div key={i} className="msg-animate" style={{
                display: "flex",
                justifyContent: msg.role === "user" ? "flex-end" : "flex-start"
              }}>
                {msg.role === "system" && (
                  <div style={{
                    background: "#f0fdf4", border: "1px solid #bbf7d0",
                    borderRadius: 10, padding: "10px 14px",
                    fontSize: 13, color: "#166534", maxWidth: 480
                  }}>
                    {msg.text}
                  </div>
                )}
                {msg.role === "user" && (
                  <div style={{
                    background: "#4f46e5", color: "#fff",
                    borderRadius: "16px 16px 4px 16px",
                    padding: "10px 16px", fontSize: 14,
                    maxWidth: 480, lineHeight: 1.5
                  }}>
                    {msg.text}
                  </div>
                )}
                {msg.role === "agent" && (
                  <div style={{ maxWidth: 600 }}>
                    <div style={{
                      background: "#fff", border: "1px solid #e8e8e8",
                      borderRadius: "4px 16px 16px 16px",
                      padding: "12px 16px", fontSize: 14,
                      lineHeight: 1.7, color: "#1a1a2e"
                    }}>
                      {msg.claims?.length ? msg.claims.map((claim, index) => (
                        <div key={index} style={{ marginTop: index ? 12 : 0, overflowWrap: "anywhere" }}>
                          {claim.text}
                          <details>
                            <summary style={{ cursor: "pointer", color: "#4338ca", fontWeight: 600, fontSize: 13 }}>
                              Page {claim.page} · View evidence
                            </summary>
                            <blockquote style={{
                              margin: "6px 0", padding: "8px 12px", background: "#f5f5ff",
                              borderLeft: "3px solid #818cf8", whiteSpace: "pre-wrap"
                            }}>{claim.excerpt}</blockquote>
                          </details>
                        </div>
                      )) : msg.text}
                    </div>
                    {msg.pages?.length > 0 && (
                      <div style={{ display: "flex", gap: 4, marginTop: 6, flexWrap: "wrap", alignItems: "center" }}>
                        <span style={{ fontSize: 11, color: "#aaa" }}>Pages searched</span>
                        {msg.pages.map(p => (
                          <span key={p} style={{
                            fontSize: 11, background: "#eeecff", color: "#4f46e5",
                            padding: "1px 7px", borderRadius: 99, fontWeight: 500
                          }}>
                            {p}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}

            {asking && <SkeletonMessage />}
            <div ref={bottomRef} />
          </div>

          {/* Input */}
          <div style={{
            padding: "1rem 1.5rem", background: "#fff",
            borderTop: "1px solid #e8e8e8",
            display: "flex", gap: 10, alignItems: "flex-end"
          }}>
            <textarea maxLength={4000}
              value={question}
              onChange={e => setQuestion(e.target.value)}
              onKeyDown={e => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault()
                  sendQuestion()
                }
              }}
              placeholder={selectedPaper
                ? "Ask a question about this paper... (Enter to send)"
                : "Select a paper first"}
              disabled={!selectedPaper || busy}
              rows={1}
              style={{
                flex: 1, padding: "10px 14px", borderRadius: 10,
                resize: "none", border: "1px solid #e0e0e0",
                fontSize: 14, fontFamily: "inherit", lineHeight: 1.5,
                background: selectedPaper ? "#fff" : "#fafafa",
                color: "#1a1a2e", transition: "border-color 0.15s"
              }}
            />
            <button
              onClick={() => sendQuestion()}
              disabled={!selectedPaper || busy || !question.trim()}
              style={{
                padding: "10px 20px", borderRadius: 10, border: "none",
                background: (!selectedPaper || busy || !question.trim()) ? "#e0e0e0" : "#4f46e5",
                color: (!selectedPaper || busy || !question.trim()) ? "#aaa" : "#fff",
                fontWeight: 600, fontSize: 14, cursor: "pointer", transition: "all 0.2s"
              }}>
              {asking ? "..." : "Ask"}
            </button>
          </div>
        </main>}
      </div>
      {toast && <Toast message={toast.message} type={toast.type} onClose={hideToast} />}
    </>
  )
}