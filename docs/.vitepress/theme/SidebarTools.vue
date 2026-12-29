<script setup lang="ts">
import { useData, withBase } from 'vitepress'

const { site, theme, isDark } = useData()

function toggleDark() {
  isDark.value = !isDark.value
}

function openSearch() {
  const btn = document.querySelector<HTMLButtonElement>('#local-search button')
  if (btn) {
    btn.click()
    return
  }
  window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, bubbles: true }))
}
</script>

<template>
  <section class="kb-sidebar-tools" aria-label="站点导航与工具">
    <div class="kb-sidebar-head">
      <a :href="withBase('/')" class="kb-sidebar-brand">
        {{ theme.siteTitle || site.title }}
      </a>
      <div class="kb-sidebar-actions">
        <button
          type="button"
          class="kb-icon-btn"
          :title="isDark ? '切换到浅色模式' : '切换到深色模式'"
          aria-label="主题切换"
          @click="toggleDark"
        >
          <svg
            v-if="isDark"
            viewBox="0 0 24 24"
            width="16"
            height="16"
            fill="none"
            stroke="currentColor"
            stroke-width="1.9"
            stroke-linecap="round"
            stroke-linejoin="round"
            aria-hidden="true"
          >
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41" />
          </svg>
          <svg
            v-else
            viewBox="0 0 24 24"
            width="16"
            height="16"
            fill="none"
            stroke="currentColor"
            stroke-width="1.9"
            stroke-linecap="round"
            stroke-linejoin="round"
            aria-hidden="true"
          >
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
          </svg>
        </button>
        <a
          class="kb-icon-btn"
          href="https://github.com/gracedaothanapornrei7547-beep/Robotic"
          target="_blank"
          rel="noreferrer"
          title="GitHub"
          aria-label="GitHub"
        >
          <svg
            viewBox="0 0 24 24"
            width="16"
            height="16"
            fill="currentColor"
            aria-hidden="true"
          >
            <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0 0 22 12.017C22 6.484 17.522 2 12 2z" />
          </svg>
        </a>
      </div>
    </div>

    <button
      type="button"
      class="kb-sidebar-search"
      aria-label="搜索文档"
      @click="openSearch"
    >
      <span class="kb-sidebar-search-left">
        <svg
          viewBox="0 0 20 20"
          width="14"
          height="14"
          fill="none"
          stroke="currentColor"
          stroke-width="1.8"
          stroke-linecap="round"
          stroke-linejoin="round"
          aria-hidden="true"
        >
          <path d="m14.386 14.386 4.088 4.088-4.088-4.088A7.533 7.533 0 1 1 3.733 3.733a7.533 7.533 0 0 1 10.653 10.653z" />
        </svg>
        <span>搜索文档</span>
      </span>
      <kbd class="kb-sidebar-kbd">Ctrl K</kbd>
    </button>
  </section>
</template>

<style scoped>
.kb-sidebar-tools {
  margin-bottom: 10px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--vp-c-divider);
}

@media (min-width: 960px) {
  .kb-sidebar-tools {
    width: calc(var(--vp-sidebar-width) - 64px);
  }
}

.kb-sidebar-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
  padding: 0 2px;
}

.kb-sidebar-brand {
  font-size: 0.92rem;
  font-weight: 700;
  line-height: 1.3;
  color: var(--vp-c-text-1);
  text-decoration: none;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kb-sidebar-brand:hover {
  color: var(--vp-c-brand-1);
}

.kb-sidebar-actions {
  display: flex;
  align-items: center;
  gap: 2px;
  flex-shrink: 0;
}

.kb-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: var(--vp-c-text-2);
  cursor: pointer;
  transition: color 0.15s ease, background-color 0.15s ease;
}

.kb-icon-btn:hover {
  color: var(--vp-c-text-1);
  background-color: var(--vp-c-default-soft);
}

.kb-sidebar-search {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  height: 34px;
  padding: 0 8px 0 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  background-color: var(--vp-c-bg-alt);
  color: var(--vp-c-text-2);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.15s ease, color 0.15s ease;
}

.kb-sidebar-search:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-text-1);
}

.kb-sidebar-search-left {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  min-width: 0;
}

.kb-sidebar-kbd {
  font-family: var(--vp-font-family-base);
  font-size: 11px;
  font-weight: 500;
  line-height: 18px;
  padding: 0 5px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 4px;
  color: var(--vp-c-text-2);
  background-color: transparent;
  white-space: nowrap;
}
</style>
