<template>
  <div>
    <el-table :data="rows" size="small" style="width: 100%">
      <el-table-column label="组分" width="100">
        <template #default="{ row }">
          <el-input v-model="row.name" size="small" maxlength="3" />
        </template>
      </el-table-column>
      <el-table-column label="类型" width="120">
        <template #default="{ row }">
          <el-tag
            @click="toggleType(row)"
            :type="row.type === '反应物' ? 'success' : 'info'"
            style="cursor: pointer"
          >
            {{ row.type }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column label="计量比" width="100">
        <template #default="{ row }">
          <el-input-number
            v-model="row.sto"
            :min="0"
            :step="0.1"
            size="small"
            :controls="false"
          />
        </template>
      </el-table-column>
      <el-table-column label="反应级数" width="100">
        <template #default="{ row }">
          <el-input-number
            v-model="row.order"
            :min="0"
            :step="0.1"
            size="small"
            :controls="false"
          />
        </template>
      </el-table-column>
      <el-table-column label="初始浓度(mol/L)" width="130">
        <template #default="{ row }">
          <el-input-number
            v-model="row.conc"
            :min="0"
            :step="0.01"
            size="small"
            :controls="false"
          />
        </template>
      </el-table-column>
      <el-table-column label="操作" width="80">
        <template #default="{ row, $index }">
          <el-button type="danger" size="small" text @click="deleteRow($index)">
            <i class="el-icon-delete"></i>
          </el-button>
        </template>
      </el-table-column>
    </el-table>
  </div>
</template>

<script setup lang="ts">
import { watch } from "vue";

interface Row {
  name: string;
  type: "反应物" | "产物";
  sto: number;
  order: number;
  conc: number;
}

const props = defineProps({
  modelValue: {
    type: Array as any,
    required: true,
  },
});

const emit = defineEmits(["update:modelValue", "update"]);

const rows = props.modelValue as Row[];

const toggleType = (row: Row) => {
  row.type = row.type === "反应物" ? "产物" : "反应物";
  emit("update");
};

const deleteRow = (idx: number) => {
  if (rows.length <= 1) return;
  rows.splice(idx, 1);
  emit("update");
};

watch(
  rows,
  () => {
    emit("update");
  },
  { deep: true }
);
</script>

<style scoped>
.el-tag {
  user-select: none;
}
</style>
