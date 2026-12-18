// Reuse the pinned upstream UI's dev tools before its temporary workspace is removed.
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'

const ui = resolve(process.argv[2])
const { chromium } = createRequire(resolve(ui, 'package.json'))('playwright')
if (!process.env.CHROME_BIN) throw new Error('Set CHROME_BIN for diagram validation')
const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN })
try {
  const page = await browser.newPage({ offline: true, serviceWorkers: 'block' })
  await page.addScriptTag({ path: resolve(ui, 'node_modules/mermaid/dist/mermaid.min.js') })
  await page.evaluate(() => window.mermaid.initialize({ startOnLoad: false, securityLevel: 'strict' }))
  let index = 0
  for (const file of ['README.md', 'docs/development.md', 'docs/materials-sync.md']) {
    const source = await readFile(new URL('../' + file, import.meta.url), 'utf8')
    const diagrams = [...source.matchAll(/^```mermaid[ \t]*\r?\n([\s\S]*?)^```[ \t]*\r?$/gm)]
    if (!diagrams.length) throw new Error(`Missing Mermaid diagram in ${file}`)
    for (const [, text] of diagrams) {
      const rendered = await page.evaluate(async ({ id, text }) => {
        const { svg } = await window.mermaid.render(id, text)
        return svg.includes('<svg') && !svg.includes('class="error-icon"')
      }, { id: 'diagram' + ++index, text })
      if (!rendered) throw new Error(`Failed to render diagram in ${file}`)
    }
    console.log(`Rendered ${diagrams.length} diagram(s) from ${file}`)
  }
} finally {
  await browser.close()
}
