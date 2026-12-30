import type MarkdownIt from 'markdown-it'

const TYPE_MAP: Record<string, string> = {
  abstract: 'info',
  summary: 'info',
  tldr: 'info',
  info: 'info',
  note: 'info',
  question: 'info',
  example: 'example',
  quote: 'info',
  tip: 'tip',
  hint: 'tip',
  success: 'tip',
  check: 'tip',
  warning: 'warning',
  caution: 'warning',
  attention: 'warning',
  important: 'warning',
  danger: 'danger',
  failure: 'danger',
  bug: 'danger',
  error: 'danger',
  derivation: 'derivation',
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

/**
 * 兼容现有 MkDocs 语法并原生渲染 Mermaid：
 * 1. `!!! type "标题"` 与 `??? type "标题"` / `???+ type "标题"` 提示块与折叠块
 * 2. 标题末尾的 `{: .derivation-heading }` 类名属性
 * 3. ```mermaid 代码块转为客户端 <MermaidDiagram /> 组件，避免 vitepress-plugin-mermaid 预构建白屏
 */
export function mkdocsCompatPlugin(md: MarkdownIt): void {
  // 1. 解析标题末尾的 {: .class } 属性
  md.core.ruler.before('inline', 'mkdocs_heading_attrs', (state) => {
    const tokens = state.tokens
    for (let i = 0; i < tokens.length - 1; i++) {
      if (tokens[i].type === 'heading_open' && tokens[i + 1].type === 'inline') {
        const match = tokens[i + 1].content.match(/\s*\{:\s*([^}]+)\}\s*$/)
        if (match) {
          tokens[i + 1].content = tokens[i + 1].content.slice(0, match.index).trimEnd()
          const attrs = match[1].trim().split(/\s+/)
          for (const attr of attrs) {
            if (attr.startsWith('.')) {
              tokens[i].attrJoin('class', attr.slice(1))
            }
          }
        }
      }
    }
  })

  // 2. 解析 MkDocs admonition (!!! / ??? / ???+)
  md.block.ruler.before('fence', 'mkdocs_admonition', (state, startLine, endLine, silent) => {
    if (state.sCount[startLine] - state.blkIndent >= 4) return false

    const pos = state.bMarks[startLine] + state.tShift[startLine]
    const max = state.eMarks[startLine]
    const firstLine = state.src.slice(pos, max)

    const match = firstLine.match(/^(!{3}|\?{3}\+?)\s+([a-zA-Z0-9_-]+)(?:\s+"([^"]*)")?\s*$/)
    if (!match) return false
    if (silent) return true

    const marker = match[1]
    const rawType = match[2].toLowerCase()
    const mappedType = TYPE_MAP[rawType] ?? 'info'
    const title = match[3] !== undefined ? match[3] : rawType.toUpperCase()

    let nextLine = startLine + 1
    let lastContentLine = startLine
    while (nextLine < endLine) {
      if (state.isEmpty(nextLine)) {
        nextLine++
        continue
      }
      if (state.sCount[nextLine] - state.blkIndent >= 4) {
        lastContentLine = nextLine
        nextLine++
      } else {
        break
      }
    }

    const blockEnd = lastContentLine + 1
    const isDetails = marker.startsWith('???')
    const isOpen = marker === '???+'

    const openToken = state.push('html_block', '', 0)
    openToken.map = [startLine, startLine + 1]
    if (isDetails) {
      openToken.content = `<details class="details custom-block ${mappedType}"${isOpen ? ' open' : ''}>\n<summary>${escapeHtml(title)}</summary>\n`
    } else {
      openToken.content = `<div class="custom-block ${mappedType}">\n<p class="custom-block-title">${escapeHtml(title)}</p>\n`
    }

    if (blockEnd > startLine + 1) {
      const oldBlkIndent = state.blkIndent
      const oldLineMax = state.lineMax
      const oldParentType = state.parentType

      state.blkIndent += 4
      state.lineMax = blockEnd
      state.parentType = 'blockquote' as typeof state.parentType

      state.md.block.tokenize(state, startLine + 1, blockEnd)

      state.blkIndent = oldBlkIndent
      state.lineMax = oldLineMax
      state.parentType = oldParentType
    }

    const closeToken = state.push('html_block', '', 0)
    closeToken.content = isDetails ? '</details>\n' : '</div>\n'

    state.line = blockEnd
    return true
  })

  // 3. 将 ```mermaid 代码块交由客户端 MermaidDiagram 组件渲染
  const defaultFence = md.renderer.rules.fence
  md.renderer.rules.fence = (tokens, idx, options, env, self) => {
    const token = tokens[idx]
    const info = token.info.trim().toLowerCase()
    if (info === 'mermaid') {
      const encoded = encodeURIComponent(token.content)
      return `<MermaidDiagram code="${encoded}" />\n`
    }
    if (defaultFence) {
      return defaultFence(tokens, idx, options, env, self)
    }
    return self.renderToken(tokens, idx, options)
  }

  // 3.5 图片懒加载（零 md 改动）
  md.core.ruler.after('inline', 'kb_img_lazy', (state) => {
    for (const token of state.tokens) {
      if (!token.children) continue
      for (const child of token.children) {
        if (child.type === 'image') {
          child.attrSet('loading', 'lazy')
          child.attrSet('decoding', 'async')
        }
      }
    }
  })

  // 4. 独立插图段落自动套 <figure> 与居中图注（兼容紧随其后的 *图 N ...* 段落，避免重复图注）
  md.core.ruler.after('inline', 'kb_figure_caption', (state) => {
    const tokens = state.tokens
    for (let i = 0; i < tokens.length - 2; i++) {
      if (
        tokens[i].type === 'paragraph_open' &&
        tokens[i + 1].type === 'inline' &&
        tokens[i + 2].type === 'paragraph_close' &&
        tokens[i + 1].children &&
        tokens[i + 1].children!.length === 1 &&
        tokens[i + 1].children![0].type === 'image'
      ) {
        const imgToken = tokens[i + 1].children![0]
        const alt = imgToken.content?.trim() || ''

        let mergedCaptionTokens: typeof tokens[number]['children'] | null = null
        if (
          i + 5 < tokens.length &&
          tokens[i + 3].type === 'paragraph_open' &&
          tokens[i + 4].type === 'inline' &&
          tokens[i + 5].type === 'paragraph_close' &&
          tokens[i].level === tokens[i + 3].level &&
          tokens[i + 4].children &&
          tokens[i + 4].children!.length >= 3
        ) {
          const capChildren = tokens[i + 4].children!
          if (
            capChildren[0].type === 'em_open' &&
            capChildren[capChildren.length - 1].type === 'em_close'
          ) {
            let emDepth = 0
            let cleanOuterWrap = true
            for (let k = 0; k < capChildren.length; k++) {
              if (capChildren[k].type === 'em_open') emDepth++
              else if (capChildren[k].type === 'em_close') emDepth--
              if (k < capChildren.length - 1 && emDepth <= 0) {
                cleanOuterWrap = false
                break
              }
            }
            const leadingText = tokens[i + 4].content.replace(/^[*_]+/, '').trim()
            if (cleanOuterWrap && emDepth === 0 && /^图\s*\d+/.test(leadingText)) {
              mergedCaptionTokens = capChildren.slice(1, -1)
            }
          }
        }

        if (mergedCaptionTokens) {
          tokens[i].tag = 'figure'
          tokens[i].attrJoin('class', 'kb-figure')
          tokens[i + 2].tag = 'figure'

          const capOpen = new state.Token('html_inline', '', 0)
          capOpen.content = '<figcaption class="kb-figcaption">'
          const capClose = new state.Token('html_inline', '', 0)
          capClose.content = '</figcaption>'

          tokens[i + 1].children!.push(capOpen, ...mergedCaptionTokens, capClose)
          tokens.splice(i + 3, 3)
          i += 2
          continue
        }

        if (!alt) continue

        tokens[i].tag = 'figure'
        tokens[i].attrJoin('class', 'kb-figure')
        tokens[i + 2].tag = 'figure'

        const capToken = new state.Token('html_inline', '', 0)
        capToken.content = `<figcaption class="kb-figcaption">图：${escapeHtml(alt)}</figcaption>`
        tokens[i + 1].children!.push(capToken)
        i += 2
      }
    }
  })

  // 5. 支持 ==重点内容== 荧光笔高亮语法（兼容内部行内公式与加粗）
  md.inline.ruler.after('emphasis', 'kb_mark', (state, silent) => {
    const start = state.pos
    const max = state.posMax
    if (start + 4 > max) return false
    if (state.src.charCodeAt(start) !== 0x3d || state.src.charCodeAt(start + 1) !== 0x3d) {
      return false
    }
    if (state.src.charCodeAt(start + 2) === 0x3d) return false

    let pos = start + 2
    let found = -1
    while (pos + 1 < max) {
      if (
        state.src.charCodeAt(pos) === 0x3d &&
        state.src.charCodeAt(pos + 1) === 0x3d &&
        state.src.charCodeAt(pos - 1) !== 0x5c
      ) {
        found = pos
        break
      }
      pos++
    }
    if (found === -1 || found === start + 2) return false
    if (silent) return true

    const openToken = state.push('mark_open', 'mark', 1)
    openToken.attrs = [['class', 'kb-mark']]

    const oldPosMax = state.posMax
    state.pos = start + 2
    state.posMax = found
    state.md.inline.tokenize(state)
    state.posMax = oldPosMax

    state.push('mark_close', 'mark', -1)
    state.pos = found + 2
    return true
  })

  // 6. 为所有 Markdown 表格外层包一层 .kb-table-wrap，避免宽表在桌面端或窄屏撑破正文容器
  const defaultTableOpen = md.renderer.rules.table_open
  md.renderer.rules.table_open = (tokens, idx, options, env, self) => {
    const rendered = defaultTableOpen
      ? defaultTableOpen(tokens, idx, options, env, self)
      : self.renderToken(tokens, idx, options)
    return `<div class="kb-table-wrap">${rendered}`
  }

  const defaultTableClose = md.renderer.rules.table_close
  md.renderer.rules.table_close = (tokens, idx, options, env, self) => {
    const rendered = defaultTableClose
      ? defaultTableClose(tokens, idx, options, env, self)
      : self.renderToken(tokens, idx, options)
    return `${rendered}</div>\n`
  }
}
