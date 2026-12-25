import { useState } from "react"
import axios from "axios"
import "./comparison.css"

const prompts = {
  Overview: "Compare the objectives, methods, key findings and limitations of these papers.",
  Methods: "Compare study designs, datasets, sample sizes and evaluation methods.",
  Findings: "Which findings agree or conflict? Explain any differences in how outcomes were measured.",
  Limitations: "Compare the limitations acknowledged by the authors and the implications for generalization.",
}
const letter = index => "ABCD"[index]

function Results({ report, label }) {
  return <section aria-label="Comparison results">
    <h2>Comparison</h2>
    {report.incomplete && <p role="status">Partial comparison. Some papers lack a verified answer. Review the suggested passages before drawing conclusions.</p>}
    <p>{report.question}</p>
    {!report.findings.length && <p role="status">No verifiable evidence found. Try a narrower question.</p>}
    {report.findings.map((row, index) => <article key={index}>
      <h3>{row.topic}</h3>
      <p>{row.comparison || (row.evidence.length >= 2
        ? "No joint summary passed validation. Compare the individual answers below."
        : "A joint summary needs answers from at least two papers.")}</p>
      <div className="source-grid">
        {report.sources.map(({ paper_id }, i) => {
          const item = row.evidence.find(entry => entry.source === i + 1)
          const candidate = report.candidates?.find(c => c.source === i + 1 && c.topic === row.topic)
          return <section key={paper_id}>
            <strong>{letter(i)} · {label(paper_id)}</strong>
            {item ? <>
              {item.presentation === "illustrative" && <strong>Illustrative results</strong>}
              {item.presentation === "quotation"
                ? <details>
                    <summary>Direct quotation · Page {item.page}</summary>
                    <blockquote>{item.text}</blockquote>
                  </details>
                : <p>{item.text}</p>}
              <details>
                <summary>Page {item.page} · View evidence</summary>
                <blockquote>{item.excerpt}</blockquote>
              </details>
              {item.additional?.map((citation, n) => <details key={n}>
                <summary>Page {citation.page} · {citation.role === "qualification"
                  ? "Read qualification" : "More evidence"}</summary>
                <blockquote>{citation.excerpt}</blockquote>
              </details>)}
            </> : candidate ? <>
              <p>{candidate.numeric_rejection
                ? "No verified answer. A quantity could not be confirmed. Check the original passage and its units."
                : "No verified answer. Check this suggested passage for relevance."}</p>
              <details>
                <summary>Page {candidate.page} · Review suggestion</summary>
                <blockquote>{candidate.excerpt}</blockquote>
              </details>
            </> : <p>No verified passage for this topic.</p>}
          </section>
        })}
      </div>
    </article>)}
    <h3>Pages searched</h3>
    {report.sources.map(({paper_id, pages_searched}, i) =>
      <p key={paper_id}>{letter(i)} · {label(paper_id)} — {pages_searched.join(", ") || "No passages"}</p>)}
    <small>Check the original passages before relying on the comparison.</small>
  </section>
}

export default function Comparison({ papers, initial, label, api, headers, loading, unavailable, retry }) {
  const [selected, setSelected] = useState(papers.includes(initial) ? [initial] : [])
  const [question, setQuestion] = useState(prompts.Overview)
  const [pending, setPending] = useState(false)
  const [report, setReport] = useState(null)
  const [error, setError] = useState("")

  function toggle(id) {
    setSelected(selected.includes(id) ? selected.filter(p => p !== id) : [...selected, id])
    setReport(null)
    setError("")
  }

  async function submit(e) {
    e.preventDefault()
    if (pending || selected.length < 2 || !question.trim()) return
    setPending(true)
    setError("")
    setReport(null)
    try {
      const {data} = await axios.post(api + "/compare", {
        question: question.trim(), paper_ids: selected
      }, {headers, timeout: 60000})
      if (data.sources.length !== selected.length ||
          data.sources.some((source, i) => source.paper_id !== selected[i])) {
        throw new Error("Unexpected sources")
      }
      setReport({...data, question: question.trim()})
    } catch (err) {
      setError(err.response?.status === 404
        ? "A selected paper is unavailable. Refresh your library and select again."
        : err.response?.data?.detail || "Comparison failed. Please try again.")
    } finally {
      setPending(false)
    }
  }

  return <main className="compare">
    <div>
      <h1>Compare papers</h1>
      <p>Choose two to four papers. Each question starts a fresh comparison.</p>
      {loading ? <p role="status">Loading library…</p>
        : unavailable ? <button onClick={retry}>Retry loading library</button>
        : papers.length < 2 ? <p role="status">Upload at least two different PDFs in your library to compare them.</p>
        : <form onSubmit={submit}>
        <fieldset disabled={pending}>
          <legend>Selected · {selected.length} / 4</legend>
          <div className="paper-picker">
            {papers.map(id => {
              const i = selected.indexOf(id)
              return <label key={id}>
                <input type="checkbox" checked={i >= 0} onChange={() => toggle(id)}
                  disabled={i < 0 && selected.length >= 4} />
                {i >= 0 && <b>{letter(i)}</b>} {label(id)}
              </label>
            })}
          </div>
          <div className="presets">
            {Object.entries(prompts).map(([name, text]) =>
              <button type="button" key={name} aria-pressed={question === text}
                onClick={() => setQuestion(text)}>{name}</button>)}
          </div>
          <label>Comparison question
            <textarea value={question} maxLength={4000} rows={3} onChange={e => setQuestion(e.target.value)} />
          </label>
          <button className="run" disabled={selected.length < 2 || !question.trim()}>
            {pending ? "Comparing…" : "Run comparison"}
          </button>
        </fieldset>
      </form>}
      {error && <p role="alert">{error}</p>}
      {pending && <p role="status">Checking evidence in {selected.length} papers…</p>}
      {report && <Results report={report} label={label} />}
    </div>
  </main>
}
