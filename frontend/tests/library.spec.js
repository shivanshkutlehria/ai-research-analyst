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

test("compare duplicate filenames, inspect evidence and reset selection", async ({ page }) => {
  const names = { aaaaaaaa1: "Study.pdf", bbbbbbbb2: "Study.pdf", c: "Third.pdf", d: "Fourth.pdf", e: "Fifth.pdf" }
  await page.route("https://api.invalid/**", async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path === "/ready") return route.fulfill({ json: { status: "ready" } })
    if (path === "/papers") return route.fulfill({ json: { names, papers: Object.keys(names) } })
    expect(path).toBe("/compare")
    expect(request.headers().authorization).toBe("Bearer " + token)
    const {paper_ids, question} = request.postDataJSON()
    expect(paper_ids).toEqual(["aaaaaaaa1", "bbbbbbbb2"])
    expect(question).toContain("study designs")
    return route.fulfill({json: {
      sources: paper_ids.map(paper_id => ({paper_id, pages_searched:[1]})),
      incomplete: true,
      candidates: [{source:2, topic:"Design", page:2, numeric_rejection:true, excerpt:"A related study design."}],
      findings: [{topic:"Design", comparison:"", evidence:[
        {source:1, page:1, text:"Randomized", excerpt:"Subjects were randomly assigned.",
         additional:[{page:2,role:"support",excerpt:"Assignment used a random seed."}]}
      ]}]
    }})
  })
  await page.goto("/")
  await page.getByText("Continue with Google").click()
  await page.getByRole("link",{name:"Paper Comparison"}).click()
  const boxes = page.getByRole("checkbox")
  await boxes.nth(0).check()
  const run = page.getByRole("button",{name:"Run comparison"})
  await expect(run).toBeDisabled()
  await boxes.nth(1).check()
  await page.getByRole("button",{name:"Methods"}).click()
  await run.click()
  await page.getByText("Page 1 · View evidence").click()
  await expect(page.getByText("Subjects were randomly assigned.")).toBeVisible()
  await page.getByText("Page 2 · More evidence").click()
  await expect(page.getByText("Assignment used a random seed.")).toBeVisible()
  await expect(page.getByText(/Partial comparison/)).toBeVisible()
  await expect(page.getByText(/No verified answer.*quantity could not be confirmed/)).toBeVisible()
  await page.getByText("Page 2 · Review suggestion").click()
  await expect(page.getByText("A related study design.")).toBeVisible()
  await boxes.nth(2).check()
  await expect(page.getByText("Design",{exact:true})).toHaveCount(0)
  await boxes.nth(3).check()
  await expect(boxes.nth(4)).toBeDisabled()
  await page.getByRole("link",{name:"Paper Analysis"}).click()
  await expect(page.getByText("Drop PDF here")).toBeVisible()
})

test("protected comparison deep link, reload, history and mobile library", async ({ page }) => {
  await page.route("https://api.invalid/**", r => r.fulfill({json: {papers:["a"],names:{a:"Read.pdf"}}}))
  await page.goto("/compare")
  await expect(page.getByRole("navigation")).toHaveCount(0)
  await page.getByText("Continue with Google").click()
  const compare = page.getByRole("link", { name: "Paper Comparison" })
  await expect(compare).toHaveAttribute("aria-current","page")
  await expect(page).toHaveURL(/\/compare$/)
  await page.reload()
  await expect(page.getByText(/Upload at least two/)).toBeVisible()
  await page.getByRole("button",{ name:"📄 Read.pdf" }).click()
  await expect(page).toHaveURL(/\/analysis$/)
  await page.getByRole("textbox").fill("Draft question")
  await compare.click()
  await page.goBack()
  await expect(page.getByRole("textbox")).toHaveValue("Draft question")
  await page.goForward()
  await expect(page.getByRole("heading",{name:"Compare papers"})).toBeVisible()
  await page.setViewportSize({width:375,height:800})
  await page.getByRole("button",{name:"Library",exact:true}).click()
  await page.getByRole("button",{ name:"📄 Read.pdf" }).click()
  await expect(page.getByRole("textbox")).toHaveValue("Draft question")
  await page.reload()
  await expect(page.getByRole("link",{name:"Paper Analysis"})).toHaveAttribute("aria-current","page")
})
