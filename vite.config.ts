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
  // 开发服务器代理：将前端请求转发到本地 Django 后端 (开发时使用)
  server: {
    proxy: {
      // 将 /analyze、/download 等 API 请求代理到后端
      "/analyze": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/download": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        secure: false,
      },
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
