import { spawn, type ChildProcess } from "node:child_process";
import { expect, test } from "@playwright/test";
import { login, say, sidebar, startCall } from "./helpers";

const doneCards = (page: import("@playwright/test").Page) =>
  sidebar(page).locator("div.rounded-lg.border-2").filter({ has: page.getByRole("button", { name: "debug" }) });
const linkState = (page: import("@playwright/test").Page) =>
  sidebar(page).locator("span.text-slate-500").first();

test("network drop: the stream reconnects and no suggestion is lost", async ({ page, context }) => {
  await login(page);
  await startCall(page, "C006");
  await say(page, "How do I set up AutoPay?");
  await expect(doneCards(page)).toHaveCount(1, { timeout: 20_000 });

  await say(page, "Is there a fee if I cancel before my agreement ends?");
  await expect(page.getByText("not sent yet")).toHaveCount(0); // the line reached the server
  await context.setOffline(true); // its suggestion is produced while the browser is offline
  await expect(linkState(page)).toHaveText(/reconnecting|unavailable/, { timeout: 15_000 });
  await expect(page.getByText("Assist unavailable.")).toBeVisible();

  await context.setOffline(false);
  await expect(linkState(page)).toHaveText("live", { timeout: 20_000 });
  await expect(doneCards(page)).toHaveCount(2, { timeout: 20_000 }); // replayed, not lost
  await page.waitForTimeout(1500);
  await expect(doneCards(page)).toHaveCount(2); // and not duplicated
});

// ---------------------------------------------------------------- backend down
const REPO = new URL("../..", import.meta.url).pathname;
const procs: ChildProcess[] = [];
function run(cmd: string, args: string[], env: Record<string, string> = {}, cwd = REPO) {
  const p = spawn(cmd, args, { cwd, env: { ...process.env, ...env }, detached: true, stdio: "ignore" });
  procs.push(p);
  return p;
}
function stop(p: ChildProcess) {
  try { process.kill(-p.pid!, "SIGTERM"); } catch { /* already gone */ }
}
async function waitUp(url: string, ms = 180_000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    try { if ((await fetch(url)).ok) return; } catch { /* not yet */ }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`${url} did not come up`);
}
test.afterAll(() => procs.forEach(stop));

test("backend down: sidebar says unavailable, the call goes on, assist resumes", async ({ page }) => {
  test.setTimeout(400_000);
  const backend = () => run("uv", ["run", "python", "frontend/e2e/backend.py", "8092", "--db", "app_e2e_down", ...(procs.length ? ["--keep-db"] : [])]);
  let api = backend();
  run("npx", ["vite", "preview", "--outDir", ".e2e-dist", "--port", "5184", "--strictPort", "--host", "127.0.0.1", "--bypass-lock"],
    { VITE_PROXY_TARGET: "http://127.0.0.1:8092" }, `${REPO}frontend`);
  await waitUp("http://127.0.0.1:8092/healthz");
  await waitUp("http://127.0.0.1:5184/");

  await login(page, "http://127.0.0.1:5184");
  await startCall(page, "C006");
  await say(page, "How do I set up AutoPay?");
  await expect(doneCards(page)).toHaveCount(1, { timeout: 20_000 });

  stop(api);
  await expect(page.getByText("Assist unavailable.")).toBeVisible({ timeout: 20_000 });
  await expect(page.getByPlaceholder("Ask the assistant…")).toBeDisabled();
  // The conversation pane keeps working: the line is shown and kept for later.
  await say(page, "Is there a fee if I cancel before my agreement ends?");
  await expect(page.getByText("Is there a fee if I cancel before my agreement ends?")).toBeVisible();
  await expect(page.getByText("not sent yet")).toBeVisible();

  api = backend(); // same database: the call is still there
  await waitUp("http://127.0.0.1:8092/healthz");
  await expect(linkState(page)).toHaveText("live", { timeout: 30_000 });
  await expect(page.getByText("Assist unavailable.")).toHaveCount(0);
  await expect(page.getByText("not sent yet")).toHaveCount(0, { timeout: 15_000 }); // resent
  await expect(doneCards(page)).toHaveCount(2, { timeout: 30_000 }); // assist resumed
});
