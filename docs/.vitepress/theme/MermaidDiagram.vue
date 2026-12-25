<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'

const props = defineProps<{
  code: string
}>()

const { isDark } = useData()
const svgHtml = ref('')
const errorMsg = ref('')

let renderCounter = 0

async function renderDiagram() {
  try {
    const decoded = decodeURIComponent(props.code)
    const mod = await import('mermaid/dist/mermaid.esm.min.mjs')
    const mermaid = mod.default
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: isDark.value ? 'dark' : 'neutral',
      fontFamily: "'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif",
      fontSize: 13,
      flowchart: {
        htmlLabels: true,
        wrappingWidth: 420,
        padding: 14,
        nodeSpacing: 22,
        rankSpacing: 26,
        curve: 'basis',
        useMaxWidth: true,
      },
      themeVariables: {
        fontFamily: "'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif",
        fontSize: '13px',
      },
    })
    const id = `mermaid-${Date.now()}-${++renderCounter}`
    const { svg } = await mermaid.render(id, decoded)
    svgHtml.value = svg
    errorMsg.value = ''
  } catch (err) {
    errorMsg.value = err instanceof Error ? err.message : String(err)
  }
}

onMounted(() => {
  renderDiagram()
})

watch(isDark, () => {
  renderDiagram()
})
</script>

<template>
  <div class="vp-mermaid-wrap">
    <div v-if="svgHtml" class="vp-mermaid-svg" v-html="svgHtml" />
    <pre v-else-if="errorMsg" class="vp-mermaid-fallback">{{ decodeURIComponent(code) }}</pre>
    <div v-else class="vp-mermaid-loading">正在渲染流程图...</div>
  </div>
</template>

<style scoped>
.vp-mermaid-wrap {
  margin: 1rem auto;
  padding: 0.75rem 0.5rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-soft);
  overflow-x: auto;
  text-align: center;
}

.vp-mermaid-svg :deep(svg) {
  display: inline-block;
  max-width: 100%;
  height: auto;
  font-family: 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif !important;
}

.vp-mermaid-svg :deep(foreignObject) {
  overflow: visible !important;
}

.vp-mermaid-svg :deep(.nodeLabel),
.vp-mermaid-svg :deep(.label) {
  font-family: 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif !important;
  font-size: 13px !important;
  line-height: 1.45 !important;
}

.vp-mermaid-svg :deep(.node rect),
.vp-mermaid-svg :deep(.node polygon) {
  rx: 6px;
  ry: 6px;
}

.vp-mermaid-loading {
  color: var(--vp-c-text-3);
  font-size: 0.85rem;
  padding: 0.75rem 0;
}

.vp-mermaid-fallback {
  text-align: left;
  font-size: 0.85rem;
  padding: 0.75rem 1rem;
  border-radius: 8px;
  background: var(--vp-c-bg-soft);
}
</style>
