import { test, expect } from "@playwright/test"
import { Buffer } from "node:buffer"

const encode = data => Buffer.from(JSON.stringify(data)).toString("base64url")
const email = "scholar@example.org"
const password = "test-password-123"
const session = {
  access_token: [encode({ alg: "HS256" }), encode({ exp: Date.now()/1000 + 3600 }), "ZmFrZQ"].join("."),
  refresh_token: "fake", token_type: "bearer", expires_in: 3600,
  user: { email, id: "one", user_metadata: { full_name: "Scholar" } },
}
const button = (page, name) => page.getByRole("button", {name, exact:true})
const login = async page => {
  await page.goto("/")
  await button(page,"Sign up or login").click()
  await page.getByLabel("Email address").fill(email)
}
const secret = page => page.getByLabel("Password", {exact:true})

test.beforeEach(async ({page}) => {
  let name = "Scholar"
  await page.route("https://api.invalid/**", r => r.fulfill({json:{papers:[]}}))
  await page.route("https://mock.supabase.co/**", r => {
    const req = r.request()
    const path = new URL(req.url()).pathname
    if (path.endsWith("/profiles")) return r.fulfill({json:[{full_name:name}]})
    if (path.endsWith("/user")) {
      if (req.method() === "PUT") name = req.postDataJSON().data?.full_name || name
      return r.fulfill({json:{ ...session.user, user_metadata:{full_name:name} }})
    }
    if (path.endsWith("/token")) {
      const data = req.postDataJSON()
      if (data.auth_code) expect(data.code_verifier).toBeTruthy()
      if (data.password === "invalid") return r.fulfill({status:400,json:{error_code:"invalid_credentials",msg:"Invalid login credentials"}})
      return r.fulfill({json:session})
    }
    return r.fulfill({json:{}})
  })
})

test("email signup validates, sends metadata and verifies through PKCE",async ({page}) => {
  await page.setViewportSize({width:360,height:740})
  await login(page)
  await button(page,"New here? Create account").click()
  await expect(button(page,"Continue with Google")).toBeVisible()
  await page.getByLabel("Full name").fill("Scholar")
  await secret(page).fill(password)
  const confirm = page.getByLabel("Confirm password",{exact:true})
  await confirm.fill("wrong")
  await button(page,"Create account").click()
  await expect(page.getByRole("alert")).toContainText("do not match")
  await confirm.fill(password)
  await page.route("**/signup**", r => {
    const body = r.request().postDataJSON()
    expect(body.data.full_name).toBe("Scholar")
    expect(body.email).toBe(email)
    expect(body.code_challenge).toBeTruthy()
    return r.fulfill({json:session.user})
  })
  await button(page,"Create account").click()
  await expect(page.getByRole("status")).toContainText("check your inbox")
  await expect(page.getByText("Drop PDF here")).toHaveCount(0)
  await page.goto("/?code=verified")
  await button(page,"Library").click()
  await expect(page.getByText("Drop PDF here")).toBeVisible()
  await expect(page).toHaveURL("http://127.0.0.1:4199/analysis")
})

test("login errors, profile edit, refresh and sign out",async ({page}) => {
  await login(page)
  await secret(page).fill("invalid")
  await button(page,"Show password").click()
  await expect(secret(page)).toHaveAttribute("type","text")
  await button(page,"Sign in").click()
  await expect(page.getByRole("alert")).toContainText("Incorrect")
  await secret(page).fill(password)
  await button(page,"Sign in").click()
  await button(page,"Scholar").click()
  await expect(page.getByText("Profile synced")).toBeVisible()
  await page.getByLabel("Full name").fill("Ada")
  await button(page,"Save name").click()
  await expect(button(page,"Ada")).toBeVisible()
  await page.reload()
  await expect(button(page,"Ada")).toBeVisible()
  await button(page,"Sign out").click()
  await expect(button(page,"Sign up or login")).toBeVisible()
  await page.reload()
  await expect(button(page,"Continue with Google")).toBeVisible()
})

test("recovery never opens the dashboard before password update",async ({page}) => {
  await login(page)
  await button(page,"Forgot password?").click()
  await button(page,"Send reset link").click()
  await expect(page.getByRole("status")).toContainText("reset email")
  await page.goto("/?reset=1&code=recovered")
  await expect(button(page,"Update password")).toBeVisible()
  await page.reload()
  await expect(button(page,"Update password")).toBeVisible()
  await expect(page.getByText("Drop PDF here")).toHaveCount(0)
  await secret(page).fill(password)
  await page.getByLabel("Confirm password",{exact:true}).fill(password)
  const updated = page.waitForRequest(r=>r.method()==="PUT" && r.url().endsWith("/user"))
  await button(page,"Update password").click()
  expect((await updated).postDataJSON().password).toBe(password)
  await expect(button(page,"Sign in")).toBeVisible()
  await page.getByLabel("Email address").fill(email)
  await secret(page).fill(password)
  await button(page,"Sign in").click()
  await expect(page.getByText("Drop PDF here")).toBeVisible()
})

test("expired link does not open protected screens",async ({page}) => {
  await page.goto("/?error=access_denied&error_code=otp_expired")
  await expect(page.getByRole("alert")).toContainText("expired")
  await expect(page.getByText("Drop PDF here")).toHaveCount(0)
})

test("duplicate email has a neutral response",async ({page}) => {
  await login(page)
  await button(page,"New here? Create account").click()
  await page.getByLabel("Full name").fill("Scholar")
  await secret(page).fill(password)
  await page.getByLabel("Confirm password",{exact:true}).fill(password)
  await page.route("**/signup**",r=>r.fulfill({json:{...session.user,identities:[]}}))
  await button(page,"Create account").click()
  await expect(page.getByRole("status")).toContainText("check your inbox")
  await expect(button(page,"Sign in")).toBeVisible()
})
