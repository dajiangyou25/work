<template>
  <div class="analysis-container">
    <el-alert
      v-if="errorMsg"
      :title="errorMsg"
      type="error"
      closable
      @close="errorMsg = ''"
    />

    <div class="main-content">
      <div class="form-section">
        <el-card class="section-card">
          <template #header>
            <div class="card-header">
              <span>反应器参数</span>
            </div>
          </template>
          <el-form :model="formData" label-width="120px" size="small">
            <el-form-item label="直径 (m)">
              <el-input-number v-model="formData.diameter" :step="0.0001" />
            </el-form-item>
            <el-form-item label="长度 (m)">
              <el-input-number v-model="formData.length" :step="0.01" />
            </el-form-item>
            <el-form-item label="传热系数 (W/(m²·K))">
              <el-input-number v-model="formData.heat_trans_coef" :step="1" />
            </el-form-item>
            <el-form-item label="冷却温度 (°C)">
              <el-input-number v-model="formData.cooling_temp" :step="0.1" />
            </el-form-item>
            <el-form-item label="密度 (kg/m³)">
              <el-input-number v-model="formData.density" :step="1" />
            </el-form-item>
            <el-form-item label="比热容 (J/(kg·K))">
              <el-input-number v-model="formData.scp" :step="1" />
            </el-form-item>
            <el-form-item label="反应温度 (°C)">
              <el-input-number v-model="formData.reaction_temp" :step="0.1" />
            </el-form-item>
            <el-form-item label="体积流量 (mL/min)">
              <el-input-number v-model="formData.vol_rate" :step="0.1" />
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="section-card">
          <template #header>
            <div class="card-header">
              <span>反应方程式编辑</span>
              <el-button type="primary" size="small" @click="addRow"
                >+ 添加组分</el-button
              >
            </div>
          </template>
          <reaction-table
            v-model="formData.components"
            @update="updateEquation"
          />
          <div class="equation-display">
            方程式: <span class="equation">{{ equation }}</span>
          </div>
        </el-card>

        <el-card class="section-card">
          <template #header>
            <div class="card-header">
              <span>实验数据</span>
            </div>
          </template>
          <el-form :model="formData" label-width="120px" size="small">
            <el-form-item label="长度 (cm)">
              <el-input
                v-model="formData.x_data"
                type="textarea"
                :rows="3"
                placeholder="空格分隔，如: 0 7 14 21 28"
              />
            </el-form-item>
            <el-form-item label="温度 (°C)">
              <el-input
                v-model="formData.temp_data"
                type="textarea"
                :rows="3"
                placeholder="空格分隔，如: -14.5 -12.8 -14.4"
              />
            </el-form-item>
            <el-form-item label="出口浓度 (mol/L)">
              <el-input
                v-model="formData.conc_out"
                type="textarea"
                :rows="2"
                placeholder="可选，空格分隔"
              />
            </el-form-item>
            <el-button
              :loading="isLoading"
              type="primary"
              @click="handleSubmit"
              block
            >
              开始分析
            </el-button>
          </el-form>
        </el-card>
      </div>

      <div class="result-section">
        <result-card v-if="result" :data="result" @download="downloadResult" />
        <div v-else-if="isLoading" class="loading-state">
          <el-progress :percentage="loadingPercent" />
          <p>正在进行参数拟合...</p>
        </div>
        <div v-else class="empty-state">
          <p>填写参数后点击"开始分析"进行拟合</p>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed } from "vue";
import { ElMessage } from "element-plus";
import ReactionTable from "./ReactionTable.vue";
import ResultCard from "./ResultCard.vue";
import { submitAnalysis } from "../api";
import { validateFormData, indexToLabel } from "../utils";

interface Component {
  name: string;
  type: "反应物" | "产物";
  sto: number;
  order: number;
  conc: number;
}

const formData = ref({
  diameter: 0.0019,
  length: 3.28,
  heat_trans_coef: 100,
  cooling_temp: -15,
  density: 1000,
  scp: 4200,
  reaction_temp: -15,
  vol_rate: 10,
  components: [
    { name: "A", type: "反应物" as const, sto: 1, order: 1, conc: 0.6 },
    { name: "B", type: "反应物" as const, sto: 1, order: 1, conc: 1.0 },
    { name: "C", type: "产物" as const, sto: 1, order: 0, conc: 0 },
  ],
  x_data: "0 7 14 21 28 40 52 76 98 120 142 164 246 328",
  temp_data:
    "-14.5 -12.8 -14.4 -14.7 -14.9 -14.9 -14.9 -15 -14.8 -14.9 -14.8 -14.8 -14.9 -14.9",
  conc_out: "",
});

const result = ref(null);
const isLoading = ref(false);
const loadingPercent = ref(0);
const errorMsg = ref("");

const addRow = () => {
  const newIndex = formData.value.components.length;
  formData.value.components.push({
    name: "",
    type: "产物",
    sto: 1,
    order: 0,
    conc: 0,
  });
  autoNameRows();
};

const autoNameRows = () => {
  formData.value.components.forEach((comp, idx) => {
    if (!comp.name || comp.name.trim() === "") {
      comp.name = indexToLabel(idx);
    }
  });
};

const equation = computed(() => {
  const reactants: string[] = [];
  const products: string[] = [];
  formData.value.components.forEach((c) => {
    const stoStr = c.sto === 1 ? "" : String(c.sto);
    if (c.type === "反应物") reactants.push(stoStr + c.name);
    else products.push(stoStr + c.name);
  });
  return `${reactants.join(" + ")} → ${products.join(" + ")}`;
});

const updateEquation = () => {
  // 触发 computed 更新
};

const handleSubmit = async () => {
  try {
    errorMsg.value = "";

    const validation = validateFormData(formData.value);
    if (!validation.valid) {
      errorMsg.value = validation.message || "参数验证失败";
      return;
    }

    const payload = {
      ...formData.value,
      stoichiometry: formData.value.components.map((c) =>
        c.type === "反应物" ? -c.sto : c.sto
      ),
      reaction_orders: formData.value.components.map((c) => c.order),
      components: formData.value.components.map((c) => ({
        name: c.name,
        conc: c.conc,
      })),
    };

    isLoading.value = true;
    loadingPercent.value = 10;

    const progressInterval = setInterval(() => {
      loadingPercent.value = Math.min(loadingPercent.value + 15, 90);
    }, 500);

    const response = await submitAnalysis(payload);
    clearInterval(progressInterval);

    if (response.success) {
      loadingPercent.value = 100;
      result.value = response.result;
      ElMessage.success("分析完成");
    } else {
      throw new Error(response.error || "分析失败");
    }
  } catch (err: any) {
    errorMsg.value = err.message || "请求失败，请检查网络连接";
  } finally {
    isLoading.value = false;
    loadingPercent.value = 0;
  }
};

const downloadResult = (filename: string) => {
  window.location.href = `/download/${filename}/`;
};
</script>

<style scoped>
.analysis-container {
  padding: 16px;
}

.main-content {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
}

@media (max-width: 1200px) {
  .main-content {
    grid-template-columns: 1fr;
  }
}

.form-section {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.result-section {
  display: flex;
  flex-direction: column;
}

.section-card {
  margin-bottom: 0;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.equation-display {
  margin-top: 12px;
  padding: 8px 12px;
  background: #f0f9ff;
  border-radius: 4px;
  font-size: 14px;
}

.equation {
  font-family: "Courier New", monospace;
  font-weight: 600;
  color: #165dff;
}

.loading-state,
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 48px 16px;
  text-align: center;
  color: #999;
}

.loading-state {
  min-height: 300px;
}

.empty-state {
  min-height: 200px;
}
</style>
