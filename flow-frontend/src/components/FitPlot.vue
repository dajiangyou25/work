<template>
  <div ref="plotRoot" class="fit-plot-root"></div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch } from "vue";
import Plotly from "plotly.js-dist-min";

const props = defineProps<{
  x: number[]; // x_sim (meters)
  T: number[]; // T_sim (K)
  C: number[][]; // C_sim (each item: concentrations along x for a component)
  components: Array<{ name: string }>;
  xMeas?: number[]; // measured x in cm
  TMeas?: number[]; // measured temperature in °C
}>();

const plotRoot = ref<HTMLElement | null>(null);

const makeTraces = () => {
  const xCm = props.x.map((v) => v * 100); // 转为 cm 便于展示

  // 温度曲线（转换为 °C）
  const tempTrace = {
    x: xCm,
    y: props.T.map((t) => t - 273.15),
    name: "温度 (°C)",
    yaxis: "y1",
    mode: "lines",
    line: { color: "#ff7f0e", width: 2 },
  } as any;

  // 测量点（若有）
  const measuredTrace =
    props.xMeas && props.TMeas && props.xMeas.length && props.TMeas.length
      ? {
          x: props.xMeas,
          y: props.TMeas,
          name: "温度 (测)",
          yaxis: "y1",
          mode: "markers",
          marker: { color: "#d62728", size: 6, symbol: "circle" },
        }
      : null;

  // 浓度曲线：确认 C 的维度。后端返回的是 C_sim as list-of-lists (每个组分的浓度随 x)
  const concTraces = (props.C || []).map((compVals: any, idx: number) => {
    return {
      x: xCm,
      y: compVals,
      name: `浓度 ${
        props.components && props.components[idx]
          ? props.components[idx].name
          : idx
      }`,
      yaxis: "y2",
      mode: "lines",
      line: { width: 2 },
    };
  });

  const traces = [tempTrace];
  if (measuredTrace) traces.push(measuredTrace);
  return [...traces, ...concTraces];
};

const layout = {
  grid: {
    rows: 2,
    columns: 1,
    roworder: "top to bottom",
    subplots: [["xy"], ["xy2"]],
  },
  yaxis: { title: "温度 (°C)", domain: [0.62, 1], zeroline: false },
  yaxis2: { title: "浓度 (mol/L)", domain: [0, 0.48], zeroline: false },
  xaxis: { title: "长度 (cm)" },
  legend: { orientation: "h", x: 0, y: 1.15 },
  margin: { t: 40, b: 60, l: 60, r: 20 },
  hovermode: "closest",
};

let resizeObserver: ResizeObserver | null = null;
let savedRanges: Record<string, any> | null = null;

const handleRelayout = (eventData: any) => {
  const ranges: Record<string, any> = {};
  if (eventData == null) return;
  if ("xaxis.range" in eventData)
    ranges["xaxis.range"] = eventData["xaxis.range"];
  else if ("xaxis.range[0]" in eventData && "xaxis.range[1]" in eventData)
    ranges["xaxis.range"] = [
      eventData["xaxis.range[0]"],
      eventData["xaxis.range[1]"],
    ];

  if ("yaxis.range" in eventData)
    ranges["yaxis.range"] = eventData["yaxis.range"];
  else if ("yaxis.range[0]" in eventData && "yaxis.range[1]" in eventData)
    ranges["yaxis.range"] = [
      eventData["yaxis.range[0]"],
      eventData["yaxis.range[1]"],
    ];

  if ("yaxis2.range" in eventData)
    ranges["yaxis2.range"] = eventData["yaxis2.range"];
  else if ("yaxis2.range[0]" in eventData && "yaxis2.range[1]" in eventData)
    ranges["yaxis2.range"] = [
      eventData["yaxis2.range[0]"],
      eventData["yaxis2.range[1]"],
    ];

  if (Object.keys(ranges).length) {
    savedRanges = Object.assign(savedRanges || {}, ranges);
  }
};

const renderPlot = () => {
  if (!plotRoot.value) return;
  const traces = makeTraces();
  const cfg = { responsive: true, displaylogo: false };
  Plotly.newPlot(plotRoot.value, traces as any, layout, cfg).catch((e) => {
    // Plotly 可能抛错，记录到控制台
    // eslint-disable-next-line no-console
    console.error("Plotly render error", e);
  });
};

onMounted(() => {
  renderPlot();
  if (plotRoot.value) {
    resizeObserver = new ResizeObserver(() => {
      Plotly.Plots.resize(plotRoot.value as any);
      if (savedRanges && Object.keys(savedRanges).length) {
        Plotly.relayout(plotRoot.value as any, savedRanges).catch(() => {});
      }
    });
    resizeObserver.observe(plotRoot.value);
  }
});

onBeforeUnmount(() => {
  if (plotRoot.value) {
    try {
      Plotly.purge(plotRoot.value as any);
    } catch (e) {}
  }
  if (resizeObserver && plotRoot.value) {
    resizeObserver.unobserve(plotRoot.value);
  }
  if (plotRoot.value && (plotRoot.value as any).removeListener) {
    try {
      (plotRoot.value as any).removeListener("plotly_relayout", handleRelayout);
    } catch (e) {}
  }
});

watch(
  [() => props.x, () => props.T, () => props.C, () => props.components],
  () => {
    renderPlot();
  }
);
</script>

<style scoped>
.fit-plot-root {
  width: 100%;
  height: 560px; /* increase plot height for larger view */
}
</style>
