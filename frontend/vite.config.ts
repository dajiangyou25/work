import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
import path from "path";

// 构建输出到 Django static 目录（可按需调整）
export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
  build: {
    outDir: path.resolve(
      __dirname,
      "../flow_reactor_project-9.0/static/frontend"
    ),
    emptyOutDir: true,
    sourcemap: false,
  },
});
