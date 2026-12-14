import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// In dev, /api and /healthz go to the FastAPI backend on :8080 (VITE_PROXY_TARGET overrides,
// for the browser tests).
// In production the backend URL comes from VITE_API_BASE at build time.
declare const process: { env: Record<string, string | undefined> }; // node, without @types/node
const target = process.env.VITE_PROXY_TARGET ?? "http://localhost:8080";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target, changeOrigin: true },
      "/healthz": { target, changeOrigin: true },
    },
  },
});
