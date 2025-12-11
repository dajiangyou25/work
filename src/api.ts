import axios from "axios";

/**
 * CSRF token 提取
 */
export const getCsrfToken = (): string => {
  const match = document.cookie.match(/csrftoken=([^;]+)/);
  return match ? match[1] : "";
};

/**
 * axios 实例配置
 */
export const apiClient = axios.create({
  timeout: 60000,
  headers: {
    "Content-Type": "application/json",
  },
  // 开发时需要携带 Cookie（例如 Django 的 sessionid / csrftoken）
  withCredentials: true,
});

/**
 * 请求拦截器：自动添加 CSRF token
 */
apiClient.interceptors.request.use((config) => {
  config.headers["X-CSRFToken"] = getCsrfToken();
  return config;
});

/**
 * 响应拦截器
 */
apiClient.interceptors.response.use(
  (response) => response.data,
  (error) => {
    console.error("API request error:", error);
    throw error;
  }
);

/**
 * 分析接口：提交参数拟合请求
 */
export const submitAnalysis = (formData: Record<string, any>) => {
  return apiClient.post("/analyze/", formData);
};

/**
 * 获取历史记录
 */
export const getHistoryList = () => {
  return apiClient.get("/analyze/");
};

/**
 * 下载文件
 */
export const downloadFile = (filename: string) => {
  window.location.href = `/download/${filename}/`;
};
