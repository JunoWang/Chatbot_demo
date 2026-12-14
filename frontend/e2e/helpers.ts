import { expect, type Page } from "@playwright/test";

export async function login(page: Page, base = "") {
  await page.goto(base + "/");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Agent Assist", { exact: true })).toBeVisible();
}

export const sidebar = (page: Page) => page.locator("aside");
export const status = (page: Page) => sidebar(page).locator("div").first();

/** Records when each SSE message reaches the browser's network layer (independent of
 *  how busy the page's main thread is). */
export async function watchStream(page: Page) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Network.enable");
  const seen: { t: number; type: string }[] = [];
  cdp.on("Network.eventSourceMessageReceived", (e) => seen.push({ t: e.timestamp * 1000, type: e.eventName }));
  return seen;
}

export async function startCall(page: Page, customer: string) {
  await page.locator("select").first().selectOption(customer);
  await page.getByRole("button", { name: "New call" }).click();
  await expect(sidebar(page).getByText("live")).toBeVisible();
}

export async function say(page: Page, text: string) {
  await page.getByPlaceholder("Type a line…").fill(text);
  await page.getByRole("button", { name: "Send" }).click();
}
