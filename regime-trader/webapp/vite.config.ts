import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// The build is ONE self-contained HTML file, written over
// monitoring/web_static/index.html and served as-is by web_dashboard.py.
// Inlining every script and stylesheet keeps the two properties the old
// hand-written page had: no CDN (tests/test_web_dashboard.py pins the only
// external host to telegram.org), and no asset URLs to resolve — so the page
// works unchanged at "/" and under a tailscale-serve --set-path prefix.
export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile()],
  build: {
    outDir: "../monitoring/web_static",
    emptyOutDir: true,
  },
  server: {
    // `npm run dev` against a dashboard started with
    //   python main.py --web-dashboard
    proxy: { "/api": "http://127.0.0.1:8899" },
  },
});
