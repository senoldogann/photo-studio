import { defineConfig } from "vite";

export default defineConfig({
  build: { outDir: "../src/photo_studio/web", emptyOutDir: true, target: "es2023" },
  server: { proxy: { "/api": "http://127.0.0.1:7311" } },
});
