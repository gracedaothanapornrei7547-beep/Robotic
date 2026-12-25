import type MarkdownIt from 'markdown-it'
import { mathjax } from 'mathjax-full/js/mathjax.js'
import { TeX } from 'mathjax-full/js/input/tex.js'
import { SVG } from 'mathjax-full/js/output/svg.js'
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js'
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js'
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js'

/**
 * 将 raw HTML 序列化为安全的 Vue `v-html` 属性字面量。
 * 额外转义 `<` 与 `>`，避免 VitePress localSearch 的 `/<[^>]*>/g` 标签剥离器
 * 在索引阶段误吞 SVG 片段，同时 Vue 模板解析器会无损还原为原始字符串。
 */
function escapeVHtmlAttr(rawHtml: string): string {
  return JSON.stringify(rawHtml)
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

/**
 * 替代默认 `markdown-it-mathjax3` 逐公式内联字形路径与 `juice()` 样式展开：
 * 1. 每页使用独立 `SVG({ fontCache: 'global' })`，将重复字形集中到页尾 `<defs>` 中通过 `<use>` 复用；
 * 2. 公式 HTML 与页尾 `<defs>` 通过 `v-html` 注入，避免 Vue 编译器将数万个 SVG `<g>/<path>` 展开为 VNode AST；
 * 3. 基础 MathJax SVG 样式统一移至 `theme/custom.css`，彻底消除构建 OOM 并大幅降低单页体积。
 */
export function fastMathjaxPlugin(md: MarkdownIt): void {
  const adaptor = liteAdaptor()
  RegisterHTMLHandler(adaptor)
  const tex = new TeX({ packages: AllPackages })

  const inlineDoc = mathjax.document('', {
    InputJax: tex,
    OutputJax: new SVG({ fontCache: 'none' }),
  })

  let activeDoc = inlineDoc
  let pageHasMath = false

  const origRender = md.render.bind(md)
  md.render = (src: string, env?: unknown): string => {
    const prevDoc = activeDoc
    const prevHasMath = pageHasMath

    const pageSvg = new SVG({ fontCache: 'global' })
    const pageDoc = mathjax.document('', {
      InputJax: tex,
      OutputJax: pageSvg,
    })

    activeDoc = pageDoc
    pageHasMath = false

    let html = ''
    let renderedHasMath = false
    try {
      html = origRender(src, env)
      renderedHasMath = pageHasMath
    } finally {
      activeDoc = prevDoc
      pageHasMath = prevHasMath
    }

    if (!renderedHasMath) {
      return html
    }

    const defsNode = (pageSvg as unknown as { fontCache?: { defs?: unknown } }).fontCache?.defs
    const defsHtml = defsNode ? adaptor.outerHTML(defsNode as Parameters<typeof adaptor.outerHTML>[0]) : ''
    if (!defsHtml || defsHtml === '<defs></defs>') {
      return html
    }

    const defsSvg = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" aria-hidden="true" focusable="false" style="position:absolute;width:0;height:0;overflow:hidden">${defsHtml}</svg>`
    return `${html}\n<div class="kb-math-defs" aria-hidden="true" v-html="${escapeVHtmlAttr(defsSvg)}"></div>\n`
  }

  const renderMath = (content: string, display: boolean): string => {
    pageHasMath = true
    let raw = adaptor.outerHTML(activeDoc.convert(content, { display }))
    if (display) {
      raw = raw.replace(/^<mjx-container /, '<mjx-container tabindex="0" ')
      return `<div class="kb-math-block" v-html="${escapeVHtmlAttr(raw)}"></div>\n`
    }
    return `<span class="kb-math-inline" v-html="${escapeVHtmlAttr(raw)}"></span>`
  }

  md.renderer.rules.math_inline = (tokens, idx) => renderMath(tokens[idx].content, false)
  md.renderer.rules.math_block = (tokens, idx) => renderMath(tokens[idx].content, true)
}
