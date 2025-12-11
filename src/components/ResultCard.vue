<template>
  <el-card v-if="data" class="result-card">
    <template #header>
      <div class="card-header">
        <span>分析结果</span>
        <el-button
          type="primary"
          size="small"
          @click="emit('download', data.saved_filename)"
          v-if="data.saved_filename"
          >下载数据</el-button
        >
      </div>
    </template>

    <el-tabs>
      <el-tab-pane label="动力学参数">
        <el-descriptions :column="1" border>
          <el-descriptions-item label="指前因子">{{
            data.pre_exponential_factor
          }}</el-descriptions-item>
          <el-descriptions-item label="活化能">{{
            data.activation_energy
          }}</el-descriptions-item>
          <el-descriptions-item label="反应焓变">{{
            data.enthalpy_change
          }}</el-descriptions-item>
        </el-descriptions>
      </el-tab-pane>

      <el-tab-pane label="反应信息">
        <el-descriptions :column="1" border>
          <el-descriptions-item label="组分">
            {{ data.components.map((c: any) => c.name).join(", ") }}
          </el-descriptions-item>
          <el-descriptions-item label="计量比">{{
            data.stoichiometry.join(", ")
          }}</el-descriptions-item>
          <el-descriptions-item label="反应级数">{{
            data.reaction_orders.join(", ")
          }}</el-descriptions-item>
        </el-descriptions>
      </el-tab-pane>

      <el-tab-pane label="出口数据">
        <div class="output-section">
          <div class="data-group">
            <h4>出口浓度</h4>
            <div
              v-for="(val, idx) in data.exit_concentration"
              :key="idx"
              class="data-row"
            >
              <span>{{ data.components[idx].name }}:</span>
              <span>{{ val }}</span>
            </div>
          </div>
          <div class="data-group">
            <h4>转化率</h4>
            <div
              v-for="(val, idx) in data.conversion_rate"
              :key="idx"
              class="data-row"
            >
              {{ val }}
            </div>
          </div>
        </div>
      </el-tab-pane>

      <el-tab-pane label="绘图">
        <fit-plot
          v-if="plotReady"
          :x="plot.x_sim"
          :T="plot.T_sim"
          :C="plot.C_sim"
          :components="plot.components"
          :x-meas="plot.x_meas"
          :T-meas="plot.T_meas"
        />
      </el-tab-pane>
    </el-tabs>
  </el-card>
</template>

<script setup lang="ts">
import FitPlot from "./FitPlot.vue";
import { computed } from "vue";

const props = defineProps({
  data: {
    type: Object as any,
    required: true,
  },
});

const emit = defineEmits(["download"]);

// 预处理绘图数据：只选择主要反应物（stoichiometry < 0）和测量温度数据点
const plot = computed(() => {
  const d = props.data || {};
  const x_sim = d.x_sim || [];
  const T_sim = d.T_sim || [];
  const C_sim = d.C_sim || [];

  // 从结果中的 input_data 提取测量点（后端保存为字符串）
  let x_meas: number[] = [];
  let T_meas: number[] = [];
  try {
    const inp = d.input_data || {};
    if (inp.x_data) {
      x_meas = String(inp.x_data)
        .split(/\s+/)
        .filter(Boolean)
        .map(Number)
        .map((v) => v / 1.0);
    }
    if (inp.temp_data) {
      T_meas = String(inp.temp_data)
        .split(/\s+/)
        .filter(Boolean)
        .map(Number)
        .map((v) => v + 273.15 - 273.15); // keep °C
      // Note: backend T_sim is in K; we will convert in FitPlot
    }
  } catch (e) {
    x_meas = [];
    T_meas = [];
  }

  // 确定主要物质索引：使用 stoichiometry 字段 (<0 为反应物)
  let components: any[] = d.components || [];
  let sto: number[] = d.stoichiometry || [];
  let mainIndices: number[] = [];
  if (sto && sto.length === components.length) {
    mainIndices = sto
      .map((s: number, idx: number) => (s < 0 ? idx : -1))
      .filter((i: number) => i >= 0);
  } else {
    // 兜底：如果没有 sto 信息，选前两个作为主要物质
    mainIndices = components.map((_c: any, i: number) => i).slice(0, 2);
  }

  const filteredC = mainIndices.map((idx: number) =>
    C_sim[idx] ? C_sim[idx] : []
  );
  const filteredComponents = mainIndices.map(
    (idx: number) => components[idx] || { name: `#${idx}` }
  );

  return {
    x_sim,
    T_sim,
    C_sim: filteredC,
    components: filteredComponents,
    x_meas,
    T_meas,
  };
});

const plotReady = computed(() => {
  return (
    plot.value.x_sim &&
    plot.value.T_sim &&
    plot.value.C_sim &&
    plot.value.components &&
    plot.value.C_sim.length > 0
  );
});
</script>

<style scoped>
.result-card {
  margin-top: 16px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.output-section {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
  padding: 16px 0;
}

.data-group h4 {
  margin-top: 0;
  margin-bottom: 12px;
  color: #333;
}

.data-row {
  display: flex;
  justify-content: space-between;
  padding: 6px 0;
  border-bottom: 1px solid #f0f0f0;
  font-size: 13px;
}

.data-row:last-child {
  border-bottom: none;
}

.data-row span:first-child {
  font-weight: 500;
  color: #666;
}

.data-row span:last-child {
  color: #165dff;
  font-family: "Courier New", monospace;
}
</style>
