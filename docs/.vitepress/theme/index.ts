import { h } from 'vue'
import DefaultTheme from 'vitepress/theme'
import MermaidDiagram from './MermaidDiagram.vue'
import ImageZoom from './ImageZoom.vue'
import SidebarTools from './SidebarTools.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'sidebar-nav-before': () => h(SidebarTools),
      'layout-bottom': () => h(ImageZoom),
    })
  },
  enhanceApp({ app }: { app: any }) {
    app.component('MermaidDiagram', MermaidDiagram)
  },
}
