import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The page calls /health and /query on its own origin. Forward them to the
// FastAPI app so local dev does not depend on browser CORS.
const api = "http://127.0.0.1:8000";
const proxy = {
  "/health": { target: api, changeOrigin: true },
  "/personas": { target: api, changeOrigin: true },
  "/query": { target: api, changeOrigin: true },
};

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy,
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
    strictPort: true,
    proxy,
  },
});
