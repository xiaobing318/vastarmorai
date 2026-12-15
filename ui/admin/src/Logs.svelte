<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { ApiError, type Localize } from './api';
  import { countLogBreaks, countLogLines, mergeWindow, type LogPage } from './log-window';
  import './logs.css';

  interface LogFile { generation: number; name: string; identity: string }
  interface Source { id: string; files: LogFile[] }
  type Selection = LogFile & { source: string };
  type Direction = 'initial' | 'before' | 'after';
  let { t, request }: {
    t: Localize;
    request: <T>(path: string, method: string, body: undefined, signal: AbortSignal) => Promise<T>;
  } = $props();

  let sources = $state.raw<Source[]>([]);
  let expanded = $state<string[]>(['supervisor']);
  let selected = $state.raw<Selection | null>(null);
  let pages = $state.raw<LogPage[]>([]);
  const content = $derived(pages.map((page) => page.text).join(''));
  const lineNumbers = $derived(Array.from({ length: countLogLines(content) }, (_, i) => String(i + 1)).join('\n'));
  let viewport = $state<HTMLDivElement>();
  let lastScrollTop = 0;
  let following = $state(false), stale = $state(false), gap = $state(false);
  let newSnapshot = $state(false);
  let catalogError = $state(false), readError = $state(false);
  let catalogLoaded = $state(false);
  let reading = $state(false);

  let mounted = false, reloadBackup = false;
  let catalogTimer: number | undefined, readTimer: number | undefined;
  let catalogRequest: AbortController | null = null, readRequest: AbortController | null = null;
  let catalogDelay = 5000, retryDelay = 1000;
  // Remember an interrupted manual page request across hide/show and network failures.
  let pending: Direction | null = null;
  const visible = () => mounted && !document.hidden;

  function label(source: string) {
    switch (source) {
      case 'launcher': return t('启动器', 'Launcher');
      case 'supervisor': return t('监控器', 'Supervisor');
      case 'gateway': return t('网关', 'Gateway');
      case 'llama': return 'llama-server';
      default: return source;
    }
  }

  function cancelRead() {
    window.clearTimeout(readTimer);
    readRequest?.abort();
    readRequest = null;
    reading = false;
  }
  function scheduleRead(direction: Direction, delay: number) {
    window.clearTimeout(readTimer);
    if (visible()) readTimer = window.setTimeout(() => void read(direction), delay);
  }
  function scheduleCatalog(delay: number) {
    window.clearTimeout(catalogTimer);
    if (visible()) catalogTimer = window.setTimeout(() => void catalog(), delay);
  }
  function openFile(source: string, file: LogFile, afterChange = false) {
    cancelRead();
    selected = { source, ...file };
    if (!afterChange) pages = [];
    stale = false;
    gap = afterChange;
    newSnapshot = true;
    readError = false;
    reloadBackup = false;
    following = file.generation === 0;
    retryDelay = 1000;
    pending = 'initial';
    void read('initial');
  }
  async function catalog() {
    if (!visible() || catalogRequest) return;
    window.clearTimeout(catalogTimer);
    const controller = new AbortController();
    catalogRequest = controller;
    try {
      const result = await request<{ sources: Source[] }>('/logs', 'GET', undefined, controller.signal);
      if (controller.signal.aborted) return;
      sources = result.sources;
      catalogLoaded = true;
      catalogError = false;
      catalogDelay = 5000;
      if (!selected) {
        const supervisor = sources.find((s) => s.id === 'supervisor')?.files.find((f) => !f.generation);
        if (supervisor) openFile('supervisor', supervisor);
      } else {
        const { source, generation } = selected;
        const file = sources.find((s) => s.id === source)?.files.find((f) => f.generation === generation);
        if (!file || file.identity !== selected.identity || stale) {
          if (file && (following || reloadBackup)) {
            openFile(selected.source, file, true);
          } else {
            cancelRead();
            pending = null;
            stale = true;
          }
        }
      }
    } catch {
      if (!controller.signal.aborted) {
        catalogError = true;
        catalogDelay = Math.min(catalogDelay * 2, 15000);
      }
    } finally {
      if (catalogRequest === controller) {
        catalogRequest = null;
        scheduleCatalog(catalogDelay);
      }
    }
  }
  async function read(direction: Direction) {
    if (!visible() || readRequest || !selected || stale) return;
    const file = selected, controller = new AbortController();
    readRequest = controller;
    reading = true;
    pending = direction;
    const query = new URLSearchParams({ identity: file.identity });
    if (direction === 'after') query.set('after', pages[pages.length - 1].after);
    if (direction === 'before') query.set('before', pages[0].before);
    const path = '/logs/' + encodeURIComponent(file.source) + '/files/' + file.generation + '?' + query;
    try {
      const page = await request<LogPage>(path, 'GET', undefined, controller.signal);
      if (controller.signal.aborted) return;
      const oldText = content;
      const oldTop = viewport?.scrollTop ?? 0;
      const pre = viewport?.querySelector('.log-text');
      const lineHeight = !following && pre ? parseFloat(getComputedStyle(pre).lineHeight) : 0;
      pages = mergeWindow(pages, page, direction);
      // A page boundary can cut a single long line in the middle of the visible text.
      const shift = direction === 'before' ? page.text.length : content.length - oldText.length - page.text.length;
      const prefix = direction === 'before' ? page.text : oldText.slice(0, -shift);
      const anchor = !following && direction !== 'initial' && viewport && pre && prefix && !/[\r\n]$/.test(prefix)
        ? horizontalAnchor(viewport, pre, oldText, shift, lineHeight) : null;
      newSnapshot = false;
      readError = false;
      retryDelay = 1000;
      pending = null;
      await tick();
      if (controller.signal.aborted) return;
      if (viewport) {
        if (following || direction === 'initial') viewport.scrollTop = viewport.scrollHeight;
        else if (direction === 'before') {
          viewport.scrollTop = oldTop + leadingBreaks(prefix, oldText) * lineHeight;
        } else {
          // Newer pages may evict old rows from the head of a full window.
          viewport.scrollTop = oldTop - leadingBreaks(prefix, content) * lineHeight;
        }
        if (anchor && pre) restoreHorizontalAnchor(viewport, pre, anchor);
        lastScrollTop = viewport.scrollTop;
      }
      if (following) scheduleRead('after', page.hasLater ? 100 : 1000);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && (error.code === 'log_file_changed' || error.code === 'log_file_missing')) {
        stale = true;
        pending = null;
        readError = false;
        scheduleCatalog(0);
      } else {
        readError = true;
        scheduleRead(direction, retryDelay);
        retryDelay = Math.min(retryDelay * 2, 15000);
      }
    } finally {
      if (readRequest === controller) {
        readRequest = null;
        reading = false;
      }
    }
  }

  // A CR at a chunk boundary shares the following LF's visual line break.
  function leadingBreaks(prefix: string, suffix: string) {
    return countLogBreaks(prefix) - Number(prefix.endsWith('\r') && suffix.startsWith('\n'));
  }

  function horizontalAnchor(view: HTMLElement, pre: Element, text: string, shift: number, lineHeight: number) {
    const bounds = view.getBoundingClientRect();
    const first = pre.getBoundingClientRect().top + parseFloat(getComputedStyle(pre).paddingTop);
    const row = first + Math.max(0, Math.floor((bounds.top - first) / lineHeight)) * lineHeight;
    const x = bounds.left + view.clientWidth / 2;
    const y = (Math.max(bounds.top, row) + Math.min(bounds.bottom, row + lineHeight)) / 2;
    const caret = document.caretPositionFromPoint?.(x, y);
    const range = caret ? document.createRange() : document.caretRangeFromPoint?.(x, y);
    if (!range) return null;
    if (caret) range.setStart(caret.offsetNode, caret.offset);
    range.collapse(true);
    if (!pre.contains(range.startContainer) || range.startContainer.nodeType !== Node.TEXT_NODE) return null;
    const before = range.cloneRange();
    before.setStart(pre, 0);
    const offset = before.toString().length;
    const seam = Math.max(0, -shift);
    // Every fully retained line after this line keeps its original horizontal layout.
    if (offset < seam || /[\r\n]/.test(text.slice(seam, offset))) return null;
    const caretX = range.getBoundingClientRect().left;
    const gutterEnd = view.querySelector('.log-numbers')?.getBoundingClientRect().right ?? bounds.left;
    if (caretX < gutterEnd || caretX > bounds.right) return null;
    return { offset: offset + shift, x: caretX };
  }
  function restoreHorizontalAnchor(view: HTMLElement, pre: Element, anchor: { offset: number; x: number }) {
    const walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
    let offset = anchor.offset;
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const length = (node as Text).length;
      if (offset <= length) {
        const range = document.createRange();
        range.setStart(node, offset);
        range.collapse(true);
        view.scrollLeft += range.getBoundingClientRect().left - anchor.x;
        return;
      }
      offset -= length;
    }
  }

  function pause() {
    following = false;
    cancelRead();
    readError = false;
    pending = null;
  }
  function resume() {
    if (!selected) return;
    cancelRead();
    following = selected.generation === 0;
    if (stale) {
      reloadBackup = !following;
      void catalog();
    } else {
      void read(newSnapshot ? 'initial' : 'after');
    }
  }
  function browse(direction: 'before' | 'after') {
    pause();
    void read(direction);
  }
  function scrolled() {
    if (!viewport) return;
    if (following && viewport.scrollTop < lastScrollTop
        && viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop > 0.5) pause();
    lastScrollTop = viewport.scrollTop;
  }
  function visibilityChanged() {
    window.clearTimeout(catalogTimer);
    cancelRead();
    catalogRequest?.abort();
    catalogRequest = null;
    if (!visible()) return;
    void catalog();
    if (selected && !stale && (pending || following))
      void read(pending ?? (newSnapshot ? 'initial' : 'after'));
  }
  onMount(() => {
    mounted = true;
    void catalog();
    document.addEventListener('visibilitychange', visibilityChanged);
    return () => {
      mounted = false;
      document.removeEventListener('visibilitychange', visibilityChanged);
      visibilityChanged();
    };
  });
</script>

<header class="page-heading"><h1>{t('日志', 'Logs')}</h1></header>
{#if catalogError}
  <p class="feedback warning" role="status">{t('暂时无法读取日志目录，正在重试。', 'Cannot read the log directory. Retrying…')}</p>
{/if}
<div class="logs-layout">
  <aside class="panel log-tree" aria-labelledby="log-files-heading">
    <h2 id="log-files-heading">{t('日志文件', 'Log files')}</h2>
    {#if !catalogLoaded && !catalogError}<p class="log-empty">{t('正在载入…', 'Loading…')}</p>{/if}
    {#each sources as source, index (source.id)}
      {#if source.id.startsWith('vastarmorai-mcp-') && !sources[index - 1]?.id.startsWith('vastarmorai-mcp-')}
        <h3 class="log-group">{t('MCP 实例', 'MCP instances')}</h3>
      {/if}
      <button class="log-source" aria-label={label(source.id)} aria-expanded={expanded.includes(source.id)}
        onclick={() => expanded = expanded.includes(source.id) ? expanded.filter((id) => id !== source.id) : [...expanded, source.id]}>
        <span class="chevron" class:open={expanded.includes(source.id)} aria-hidden="true"></span>
        <svg class="log-folder" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
          <path d="M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" />
        </svg>
        <span class="log-name">{label(source.id)}</span>
      </button>
      {#if expanded.includes(source.id)}
        <div class="log-children">
          {#each source.files as file (file.generation)}
            <button class="log-file" aria-label={file.name}
              aria-current={selected?.source === source.id && selected?.identity === file.identity && selected?.generation === file.generation ? 'page' : undefined}
              onclick={() => openFile(source.id, file)}>
              <svg class="log-file-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
                <path d="M6 3h8l4 5v13H6z M13 3v6h5" />
              </svg>
              <span class="log-name">{file.name}</span>
              {#if file.generation === 0}<small class="log-live" aria-hidden="true">LIVE</small>{/if}
            </button>
          {:else}
            <p class="log-empty">{t('尚无日志', 'No logs yet')}</p>
          {/each}
        </div>
      {/if}
    {/each}
  </aside>
  <section class="panel log-reader" aria-label={t('日志阅读器', 'Log reader')}>
    {#if selected}
      <header class="log-header">
        <div>
          <p class="log-breadcrumb">{label(selected.source)} / {selected.name}</p>
          <h2>{selected.name}</h2>
        </div>
        <div class="log-controls">
          <span class="log-state status" class:running={following && !stale && !readError} role="status">
            <span aria-hidden="true"></span>{selected.generation ? t('轮转备份', 'Backup') :
              following && !stale && !readError ? t('实时跟随', 'Following') :
              !following ? t('已暂停', 'Paused') : t('正在重连', 'Reconnecting')}
          </span>
          {#if !selected.generation && following}
            <button disabled={!pages.length} onclick={pause}>{t('暂停', 'Pause')}</button>
          {:else if !selected.generation}
            <button onclick={resume}>{t('回到最新', 'Back to latest')}</button>
          {:else if stale}
            <button onclick={resume}>{t('重新载入', 'Reload file')}</button>
          {/if}
        </div>
      </header>
      {#if stale || gap}
        <p class="log-notice" role="status">
          {#if selected.generation && stale}
            {t('这份备份已被替换或移除。请重新载入，或选择其他文件。', 'This backup was replaced or removed. Reload it or select another file.')}
          {:else if !selected.generation}
            {t('日志已轮转、截短或移除，两段内容之间可能有缺口。', 'The log was rotated, truncated or removed. There may be a gap in the output.')}
          {:else if newSnapshot}
            {t('旧备份已被替换，新的备份尚未载入。', 'The backup was replaced. Its new contents have not loaded yet.')}
          {:else}
            {t('已载入更新后的备份。', 'Loaded the updated backup.')}
          {/if}
        </p>
      {/if}
      {#if readError}<p class="log-notice" role="status">{t('暂时无法读取文件，正在重试。', 'Cannot read the file. Retrying…')}</p>{/if}
      <!-- The independently scrolling text region must receive keyboard focus. -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div class="log-viewport" bind:this={viewport} role="region" tabindex="0" aria-label={t('日志原文', 'Log contents')} onscroll={scrolled}>
        {#if content}
          <div class="log-sheet">
            <pre class="log-numbers" aria-hidden="true">{lineNumbers}</pre><pre class="log-text">{#each content.split(/\r(?!\n)/) as segment, i}{#if i}{'\r'}<br />{/if}{segment}{/each}</pre>
          </div>
        {:else if pages.length}<p class="quiet">{t('文件为空。', 'The file is empty.')}</p>
        {:else if !stale && !readError}<p class="quiet">{t('正在载入…', 'Loading…')}</p>{/if}
      </div>
      <footer class="log-footer">
        <span class="log-end">
          {#if pages.length && !pages[pages.length - 1].hasLater && !stale}
            {selected.generation || following ? t('已到文件末尾', 'End of file') :
              t('已到上次读取的位置', 'End of last read')}
          {/if}
        </span>
        <div class="log-pager">
          {#if pages[0]?.hasEarlier}
            <button disabled={newSnapshot || stale || (reading && !following)} onclick={() => browse('before')}>{t('加载更早', 'Load earlier')}</button>
          {/if}
          {#if !following && pages.length && (!selected.generation || pages[pages.length - 1].hasLater)}
            <button disabled={newSnapshot || stale || reading} onclick={() => browse('after')}>{t('加载更新', 'Load newer')}</button>
          {/if}
        </div>
      </footer>
    {:else}
      <p class="quiet">{catalogLoaded ? t('请选择左侧日志文件。', 'Select a log file on the left.') : t('正在载入…', 'Loading…')}</p>
    {/if}
  </section>
</div>
