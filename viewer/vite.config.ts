import { defineConfig } from "vite";

export default defineConfig({
  // scenes come from a running `dashsplat serve --no-open`
  server: { host: "127.0.0.1", port: 5188, proxy: { "/scenes": "http://127.0.0.1:8090" } },
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 4096 },
});
