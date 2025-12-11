<template>
  <el-card v-if="data" class="result-card">
    <template #header>
      <div class="card-header">
        <span>分析结果</span>
        <el-button
          type="primary"
          size="small"
          @click="() => emit('download', data.saved_filename)"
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
          <el-descriptions-item label="计量比">
            {{ data.stoichiometry.join(", ") }}
          </el-descriptions-item>
          <el-descriptions-item label="反应级数">
            {{ data.reaction_orders.join(", ") }}
          </el-descriptions-item>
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
    </el-tabs>
  </el-card>
</template>

<script setup lang="ts">
const props = defineProps({
  data: {
    type: Object as any,
    required: true,
  },
});

const emit = defineEmits(["download"]);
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
