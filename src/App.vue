<template>
  <el-container style="min-height: 100vh; background: #f5f7fa">
    <el-header class="app-header">
      <div class="header-content">
        <div class="title">
          <i class="el-icon-flask"></i>
          流动反应器参数拟合工具
        </div>
      </div>
    </el-header>
    <el-main class="app-main">
      <analysis-page />
    </el-main>
    <el-footer class="app-footer">
      <p>
        流动反应器参数拟合工具 &copy; 2025 | Powered by Vue 3 + Element Plus
      </p>
    </el-footer>
  </el-container>
</template>

<script setup lang="ts">
import AnalysisPage from "./components/AnalysisPage.vue";
</script>

<style>
html,
body,
#app {
  margin: 0;
  padding: 0;
  height: 100%;
}
</style>

<style scoped>
.app-header {
  background: #fff;
  border-bottom: 1px solid #e4e7eb;
  display: flex;
  align-items: center;
}

.header-content {
  display: flex;
  justify-content: space-between;
  align-items: center;
  width: 100%;
}

.title {
  font-size: 20px;
  font-weight: 600;
  color: #165dff;
  display: flex;
  align-items: center;
  gap: 8px;
}

.app-main {
  background: #f5f7fa;
}

.app-footer {
  background: #fff;
  border-top: 1px solid #e4e7eb;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #999;
  font-size: 12px;
}

.app-footer p {
  margin: 0;
}
</style>
