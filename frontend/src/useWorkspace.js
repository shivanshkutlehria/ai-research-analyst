import { useEffect, useState } from "react"

function currentPath() {
  return location.pathname.replace(/\/$/, "") === "/compare" ? "/compare" : "/analysis"
}

export function useWorkspace() {
  const [path, setPath] = useState(currentPath)
  const [libraryOpen, setLibraryOpen] = useState(false)

  useEffect(() => {
    function sync() {
      const next = currentPath()
      if (location.pathname !== next) history.replaceState(null, "", next)
      setPath(next)
      setLibraryOpen(false)
    }
    sync()
    window.addEventListener("popstate", sync)
    return () => window.removeEventListener("popstate", sync)
  }, [])

  useEffect(() => {
    document.title = (path === "/compare" ? "Paper Comparison" : "Paper Analysis") + " · Research Analyst"
    return () => { document.title = "Research Analyst" }
  }, [path])

  function navigate(next) {
    if (path !== next) history.pushState(null, "", next)
    setPath(next)
    setLibraryOpen(false)
  }

  function follow(event) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return
    event.preventDefault()
    navigate(event.currentTarget.pathname)
  }

  return { comparing: path === "/compare", navigate, follow, libraryOpen, setLibraryOpen }
}
