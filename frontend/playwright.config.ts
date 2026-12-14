import { defineConfig } from "@playwright/test";

// Browser tests against a real backend (own port, own database, stand-in model).
// Uses the installed Chrome, so no browser download is needed.
export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 15_000 },
  reporter: [["list"]],
  use: { baseURL: "http://127.0.0.1:5183", channel: "chrome", headless: true },
  webServer: process.env.E2E_EXTERNAL ? undefined : [
    {
      command: "uv run python frontend/e2e/backend.py 8091 --db app_e2e",
      cwd: "..",
      url: "http://127.0.0.1:8091/healthz",
      timeout: 180_000,
      reuseExistingServer: false,
    },
    {
      // A production build: closer to the deployed demo, and far lighter than dev mode.
      command: "npx vite build --outDir .e2e-dist && npx vite preview --outDir .e2e-dist --port 5183 --strictPort --host 127.0.0.1",
      env: { VITE_PROXY_TARGET: "http://127.0.0.1:8091" },
      url: "http://127.0.0.1:5183",
      timeout: 120_000,
      reuseExistingServer: false,
    },
  ],
});
