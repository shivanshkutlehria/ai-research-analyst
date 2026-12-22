import { test, expect } from "@playwright/test"
import { Buffer } from "node:buffer"

const encode = data => Buffer.from(JSON.stringify(data)).toString("base64url")
const token = [encode({ alg: "HS256" }), encode({ exp: Date.now() / 1000 + 3600 }), "ZmFrZQ"].join(".")
const user = { id: "test-user", email: "reader@example.org" }

test.beforeEach(async ({ page }) => {
  await page.route("https://mock.supabase.co/**", async route => {
    const url = new URL(route.request().url())
    if (url.pathname.endsWith("/authorize")) {
      expect(url.searchParams.get("provider")).toBe("google")
      expect(url.searchParams.get("prompt")).toBe("select_account")
      expect(url.searchParams.get("code_challenge")).toBeTruthy()
      return route.fulfill({ status: 302, headers: { location: "http://127.0.0.1:4199/?code=test" } })
    }
    if (url.pathname.endsWith("/token")) {
      expect(route.request().postDataJSON().code_verifier).toBeTruthy()
      return route.fulfill({ json: { user, access_token: token, refresh_token: "fake", expires_in: 3600, token_type: "bearer" } })
    }
    return route.fulfill({ json: user })
  })
})

test("sign-in, duplicate labels, cancel, delete, refresh and sign-out", async ({ page }) => {
  const names = { aaaaaaaa1: "Study.pdf", bbbbbbbb2: "Study.pdf", cccccccc3: "Other.pdf" }
  let calls = 0
  await page.route("https://api.invalid/**", async route => {
    calls++
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path === "/ready") return route.fulfill({ json: { status: "ready" } })
    expect(request.headers().authorization).toBe("Bearer " + token)
    if (request.method() === "DELETE") {
      expect(path).toBe("/papers/aaaaaaaa1")
      delete names.aaaaaaaa1
    }
    return route.fulfill({ json: { names, papers: Object.keys(names) } })
  })
  await page.goto("/")
  const login = page.getByText("Continue with Google")
  await expect(login).toBeVisible()
  expect(calls).toBe(0)
  await login.click()
  const remove = page.getByRole("button", { name: "Delete Study.pdf · aaaaaaaa" })
  await expect(remove).toBeVisible()
  await expect(page.getByText("Other.pdf", { exact: false })).toHaveText(/Other\.pdf$/)
  page.once("dialog", dialog => dialog.dismiss())
  await remove.click()
  await expect(remove).toBeVisible()
  page.once("dialog", dialog => dialog.accept())
  await remove.click()
  await expect(remove).toHaveCount(0)
  await expect(page.getByRole("button", { name: "Delete Study.pdf", exact: true })).toBeVisible()
  await page.reload()
  await expect(page.getByText(user.email)).toBeVisible()
  await page.getByRole("button", { name: "Sign out" }).click()
  await expect(login).toBeVisible()
  await expect(page.getByText(/Study\.pdf/)).toHaveCount(0)
})

test("failed readiness prevents upload and lets the user retry", async ({ page }) => {
  let ready = false
  await page.route("https://api.invalid/**", route => route.fulfill({
    status: ready ? 200 : 503, json: { papers: [] },
  }))
  await page.goto("/")
  await page.getByText("Continue with Google").click()
  await expect(page.getByText("Uploads paused")).toBeVisible()
  ready = true
  await page.getByText("API unavailable. Retry").click()
  await expect(page.getByText("Drop PDF here")).toBeVisible()
})

test("expand cited evidence separately from searched pages and show abstention", async ({ page }) => {
  await page.route("https://api.invalid/**", async route => {
    const path = new URL(route.request().url()).pathname
    if (path === "/ready") return route.fulfill({ json: { status: "ready" } })
    if (path === "/papers") return route.fulfill({ json: { papers: ["id"], names: { id: "Cedar.pdf" } } })
    const first = route.request().postDataJSON().question === "Growth?"
    return route.fulfill({ json: {
      paper_id: "id", pages_searched: [1, 2],
      answer: first ? "37 mm [Page 2]" : "Insufficient evidence.",
      claims: first ? [{ text: "37 mm", page: 2, excerpt: "Median growth was 37 mm." }] : []
    } })
  })
  await page.goto("/")
  await page.getByText("Continue with Google").click()
  await page.getByText(/Cedar\.pdf/).first().click()
  const input = page.getByRole("textbox")
  await input.fill("Growth?")
  await input.press("Enter")
  await expect(page.getByText("Pages searched")).toBeVisible()
  const quote = page.getByText("Median growth was 37 mm.")
  await expect(quote).toBeHidden()
  await page.getByText("Page 2 · View evidence").click()
  await expect(quote).toBeVisible()
  await expect(page.getByText("Page 1 · View evidence")).toHaveCount(0)
  await input.fill("Price?")
  await input.press("Enter")
  await expect(page.getByText("Insufficient evidence.")).toBeVisible()
})
