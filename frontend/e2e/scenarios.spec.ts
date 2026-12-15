import { expect, test } from "@playwright/test";
import { login, say, sidebar, startCall, watchStream } from "./helpers";

async function play(page: import("@playwright/test").Page, title: string) {
  await page.locator("select").nth(1).selectOption({ label: title });
  await page.getByRole("button", { name: "▶ Play" }).click();
}
const cards = (page: import("@playwright/test").Page) =>
  sidebar(page).locator("div.rounded-lg.border-2").filter({ hasNotText: "Post-call summary" });

test.beforeEach(async ({ page }) => { await login(page); });

test("01 billing dispute: streamed answer citing billing data and policy", async ({ page }) => {
  const seen = await watchStream(page);
  await play(page, "Billing dispute: bill went up $15");
  const first = cards(page).filter({ hasText: "✓ Use" }).first();
  await expect(first).toBeVisible({ timeout: 30_000 });
  // Pin this card: the script keeps playing, and newer cards are added above it.
  const sid = await first.getAttribute("data-suggestion-id");
  const card = sidebar(page).locator(`[data-suggestion-id="${sid}"]`);
  // The answer arrived as a stream: several chunks, spread out, before the final event.
  const doneAt = seen.find((e) => e.type === "suggestion.done")!.t;
  const deltas = seen.filter((e) => e.type === "suggestion.delta" && e.t <= doneAt).map((e) => e.t);
  expect(deltas.length).toBeGreaterThanOrEqual(3);
  expect(deltas[deltas.length - 1] - deltas[0]).toBeGreaterThan(100);
  expect(deltas[0]).toBeLessThan(doneAt);
  await expect(card.getByText("billing + policy")).toBeVisible();
  await card.getByRole("button", { name: /\[S1\] billing data/ }).click();
  await expect(card.locator("table")).toContainText("total");
  await expect(card.locator("pre")).toContainText("SELECT");
  await expect(sidebar(page).getByText("Boost Mobile")).toBeVisible();
  // The debug drawer reads the stored trace: steps, model and the LLM call records.
  await card.getByRole("button", { name: "debug" }).click();
  const drawer = card.getByLabel("debug drawer");
  await expect(drawer.getByText(/from stored trace/)).toBeVisible({ timeout: 10_000 });
  await expect(drawer).toContainText("generate");
  await expect(card.getByLabel("llm calls")).toContainText("plan");
  // feedback, then end the call and confirm an edited summary
  await card.getByRole("button", { name: "✓ Use" }).click();
  await expect(sidebar(page).getByText("Feedback saved: accept")).toBeVisible();
  await sidebar(page).getByRole("button", { name: "End call & summarize" }).click();
  const box = sidebar(page).locator("textarea");
  await expect(box).toBeVisible();
  await box.fill("Customer's bill rose $15 after the loyalty discount ended; explained the change.");
  await sidebar(page).getByRole("button", { name: "Confirm summary" }).click();
  await expect(sidebar(page).getByText("· saved (edited)")).toBeVisible();
});

test("02 policy question: DISH early termination sources", async ({ page }) => {
  await play(page, "Policy question: early termination");
  const card = cards(page).filter({ hasText: "✓ Use" }).first();
  await expect(card).toBeVisible({ timeout: 30_000 });
  await card.getByRole("button", { name: /\[D1\]/ }).click();
  await expect(card.getByText(/\(dish\/early-termination v\d+\)/)).toBeVisible();
});

test("03 brand isolation: a DISH customer only sees DISH sources", async ({ page }) => {
  await play(page, "Brand isolation: late fee waiver (DISH)");
  await expect(sidebar(page).getByText("DISH TV")).toBeVisible();
  const card = cards(page).filter({ hasText: "✓ Use" }).first();
  await expect(card).toBeVisible({ timeout: 30_000 });
  const docs = card.getByRole("button", { name: /\[D\d+\]/ });
  for (let i = 0; i < (await docs.count()); i++) {
    await docs.nth(i).click();
    await expect(card.getByText(/\(dish\//)).toBeVisible();
    await expect(card.getByText(/\(boost\//)).toHaveCount(0);
  }
});

test("04 not in the knowledge base: the call completes with a card", async ({ page }) => {
  // The "I don't know" wording needs the real embedder (see test_retrieval's xfail);
  // here the browser flow must still complete with Boost-only material.
  await play(page, "Not in the knowledge base");
  await expect(page.getByText("Do you have a military discount on any plans?")).toBeVisible({ timeout: 15_000 });
  const card = cards(page).first();
  await expect(card).toBeVisible({ timeout: 30_000 });
  await expect(card.getByText(/\(dish\//)).toHaveCount(0);
});

test("05 outage: primary model down, the backup model answers", async ({ page }) => {
  await sidebar(page).getByRole("button", { name: /Fault injection/i }).click();
  const toggle = page.getByLabel("Primary model down");
  await toggle.click(); // the box flips when the server confirms
  await expect(toggle).toBeChecked();
  await expect(sidebar(page).getByRole("button", { name: /Fault injection · ON/ })).toBeVisible();
  try {
    await play(page, "Resilience: prorated upgrade during an outage");
    const card = cards(page).filter({ hasText: "✓ Use" }).first();
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(card.getByText(/Backup model/)).toBeVisible();
  } finally {
    await page.request.post("/api/admin/faults", {
      data: { primary_model_down: false },
      headers: { Authorization: `Bearer ${await page.evaluate(() => sessionStorage.getItem("token"))}` },
    });
  }
});

test("05b outage: all models down, the sidebar shows the passages and says no answer", async ({ page }) => {
  await sidebar(page).getByRole("button", { name: /Fault injection/i }).click();
  const toggle = page.getByLabel("All models down");
  await toggle.click();
  await expect(toggle).toBeChecked();
  try {
    await startCall(page, "C006");
    await say(page, "What is the late fee policy?");
    const card = cards(page).filter({ hasText: /Sources only/ }).first();
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(card.getByText(/no answer generated/)).toBeVisible();
    await expect(card.getByText(/all models unavailable/)).toBeVisible();
    const passages = card.getByLabel("retrieved passages");
    await expect(passages).toBeVisible();
    expect((await passages.textContent())!.length).toBeGreaterThan(100); // passage text, not just titles
  } finally {
    await page.request.post("/api/admin/faults", {
      data: { all_models_down: false },
      headers: { Authorization: `Bearer ${await page.evaluate(() => sessionStorage.getItem("token"))}` },
    });
  }
});
