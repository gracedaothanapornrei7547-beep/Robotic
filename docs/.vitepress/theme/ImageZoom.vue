<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'

const activeSrc = ref('')
const activeAlt = ref('')
const activeCaptionHtml = ref('')

function close() {
  activeSrc.value = ''
  activeAlt.value = ''
  activeCaptionHtml.value = ''
}

function handleClick(e: MouseEvent) {
  const target = e.target as HTMLElement | null
  if (!target) return
  if (target.tagName === 'IMG' && target.closest('.vp-doc')) {
    const img = target as HTMLImageElement
    activeSrc.value = img.currentSrc || img.src
    activeAlt.value = img.alt || ''
    const figcaption = img.closest('.kb-figure')?.querySelector('.kb-figcaption')
    activeCaptionHtml.value = figcaption ? figcaption.innerHTML : ''
  }
}

function handleKeydown(e: KeyboardEvent) {
  if (e.key === 'Escape' && activeSrc.value) {
    close()
  }
}

onMounted(() => {
  document.addEventListener('click', handleClick)
  document.addEventListener('keydown', handleKeydown)
})

onBeforeUnmount(() => {
  document.removeEventListener('click', handleClick)
  document.removeEventListener('keydown', handleKeydown)
})
</script>

<template>
  <Teleport to="body">
    <Transition name="kb-zoom">
      <div v-if="activeSrc" class="kb-lightbox" @click="close">
        <div class="kb-lightbox-card" @click.stop="close">
          <img :src="activeSrc" :alt="activeAlt" class="kb-lightbox-img" />
          <div v-if="activeCaptionHtml" class="kb-lightbox-caption" v-html="activeCaptionHtml"></div>
          <div v-else-if="activeAlt" class="kb-lightbox-caption">{{ activeAlt }}</div>
          <div class="kb-lightbox-hint">点击任意处或按 Esc 关闭</div>
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.kb-lightbox {
  position: fixed;
  inset: 0;
  z-index: 9999;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 2rem;
  background: rgba(15, 23, 42, 0.72);
  backdrop-filter: blur(4px);
  cursor: zoom-out;
}

.kb-lightbox-card {
  max-width: min(94vw, 1280px);
  max-height: 90vh;
  display: flex;
  flex-direction: column;
  align-items: center;
  background: #ffffff;
  border-radius: 12px;
  padding: 1.25rem 1.5rem 0.9rem;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
}

.kb-lightbox-img {
  max-width: 100%;
  max-height: 76vh;
  width: auto;
  height: auto;
  display: block;
}

.kb-lightbox-caption {
  margin-top: 0.75rem;
  color: #334155;
  font-size: 0.92rem;
  font-weight: 500;
  text-align: center;
  line-height: 1.5;
}

.kb-lightbox-caption :deep(mjx-container),
.kb-lightbox-caption :deep(svg) {
  color: #334155;
  fill: currentColor;
}

.kb-lightbox-hint {
  margin-top: 0.25rem;
  color: #94a3b8;
  font-size: 0.78rem;
}

.kb-zoom-enter-active,
.kb-zoom-leave-active {
  transition: opacity 0.18s ease;
}

.kb-zoom-enter-from,
.kb-zoom-leave-to {
  opacity: 0;
}
</style>
