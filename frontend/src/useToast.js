import { useState, useCallback } from "react"

export function useToast() {
  const [toast, setToast] = useState(null)

  function showToast(message, type = "success") {
    setToast({ message, type })
  }

  const hideToast = useCallback(() => setToast(null), [])

  return { toast, showToast, hideToast }
}
