<script lang="ts">
  import { tick, type Snippet } from 'svelte';
  import type { Localize } from './api';
  import { locationLabel, type Fragment } from './knowledge';

  let { t, fragment, src, children, decisions }: {
    t: Localize; fragment: Pick<Fragment, 'location' | 'sourceLocation' | 'visual' | 'text' | 'records' | 'proofs'>;
    src: string; children?: Snippet;
    decisions?: Snippet<[number | undefined]>;
  } = $props();
  let image = $state<HTMLImageElement>(), viewport = $state<HTMLDivElement>();
  let missing = $state(false), width = $state(0), height = $state(0);
  let zoom = $state(0), selected = $state(0);
  let expanded = $state(false), recordSummary = $state<HTMLElement>();
  const steps = [25, 50, 75, 100, 150, 200, 300, 400];
  const records = $derived(fragment.records ?? []);
  const current = $derived(expanded && selected >= 0 && fragment.proofs ? selected : undefined);

  async function resize(next: number) {
    if (!viewport || !zoom || !next) {
      zoom = next;
      return;
    }
    // Keep the same chart detail in view when changing magnification.
    const x = (viewport.scrollLeft + viewport.clientWidth / 2) / viewport.scrollWidth;
    const y = (viewport.scrollTop + viewport.clientHeight / 2) / viewport.scrollHeight;
    zoom = next;
    await tick();
    viewport?.scrollTo(x * viewport.scrollWidth - viewport.clientWidth / 2,
      y * viewport.scrollHeight - viewport.clientHeight / 2);
  }

  function enlarge() {
    const current = zoom || Math.round(100 * (image?.clientWidth ?? 0) / width);
    void resize(steps.find(step => step > current) ?? steps[steps.length - 1]);
  }
</script>

<div class="compare" class:single={!children} class:expanded={zoom > 0}>
  <section>
    <h3>{t('原本', 'Original')} · {locationLabel(fragment, t)}</h3>
    {#if src && !missing}
      <div class="tools">
        <button aria-label={t('缩小', 'Zoom out')} disabled={!zoom}
          onclick={() => resize(steps[steps.indexOf(zoom) - 1] ?? 0)}>−</button>
        <button aria-label={t('放大', 'Zoom in')} disabled={!width || zoom === steps[steps.length - 1]} onclick={enlarge}>+</button>
        <button aria-label={t('原始像素（100%）', 'Actual size (100%)')} aria-pressed={zoom === 100}
          disabled={!width} onclick={() => resize(100)}>100%</button>
        <button aria-pressed={!zoom} onclick={() => resize(0)}>{t('还原', 'Fit')}</button>
        {#if width}<span role="status">{width} × {height}{#if zoom} · {zoom}%{/if}</span>{/if}
      </div>
      <!-- Keep the scrollable image accessible to arrow keys. -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div class="viewport" bind:this={viewport} role="region" tabindex={zoom ? 0 : undefined}
        aria-label={t('原图，使用方向键滚动', 'Original image, scroll with arrow keys')}>
        <img bind:this={image} {src} alt={t('原图预览', 'Original image preview')}
          style:width={zoom ? width * zoom / 100 + 'px' : undefined}
          bind:naturalWidth={width} bind:naturalHeight={height} onerror={() => missing = true} />
      </div>
    {/if}
    {#if fragment.text}<p class="transcript">{fragment.text}</p>{/if}
    {#if fragment.visual && (!src || missing)}
      <p class="quiet">{t('此片段含图像，请下载原件按片段位置核对。', 'This segment contains an image. Download the original to review it at this location.')}</p>
    {/if}
    {#if records.length}
      <details bind:open={expanded}>
        <summary bind:this={recordSummary}>{t('原始记录', 'Source records')} · {records.length}</summary>
        <select aria-label={t('按原始编号查看记录', 'View record by source number')} bind:value={selected}>
          {#each records as record, i}
            <option value={i}>{t('原生记录', 'Native record')} {i + 1} · {record?.metric} · {record?.median}</option>
          {/each}
          <option value={-1}>{t('完整原文（JSON）', 'All records (JSON)')}</option>
        </select>
        {#key selected}
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <div class="record" role="region" tabindex="0"
            aria-label={selected === -1 ? t('完整原文', 'All records') : t('原生记录 ', 'Native record ') + (selected + 1)}>
            {#if selected === -1}
              <pre>{JSON.stringify(records, null, 2)}</pre>
            {:else}
              <dl>
                {#each Object.entries(records[selected] ?? {}) as [field, value]}
                  <dt>{field}</dt>
                  <dd>{typeof value === 'string' && value ? value : JSON.stringify(value)}</dd>
                {/each}
              </dl>
            {/if}
          </div>
        {/key}
      </details>
    {/if}
  </section>
  {@render children?.()}
</div>
{#if current !== undefined && decisions}
  <div class="tools scope">
    <span role="status">{t('仅显示此条原生记录的复核结果', 'Showing decisions for native record')} · {current + 1}</span>
    <button onclick={() => { expanded = false; recordSummary?.focus(); }}>{t('返回复核列表', 'Back to decisions')}</button>
  </div>
{/if}
{@render decisions?.(current)}

<style>
  .compare { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); margin-top: 14px;
    border: 1px solid var(--line); border-radius: 8px; }
  section { padding: 14px; max-height: 48vh; overflow: auto; }
  h3 { margin: 0 0 7px; }
  .tools { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px;
    color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
  .scope { margin-top: 12px; }
  button { padding: 6px 8px; min-width: 32px; }
  button[aria-pressed="true"] { background: var(--wash); color: var(--green); border-color: var(--green); }
  .viewport { overflow: auto; max-height: 52vh; }
  [role="region"]:focus-visible { outline: 2px solid var(--green); outline-offset: 2px; }
  img { display: block; margin-inline: auto; height: auto; max-width: 100%; max-height: 34vh; }
  .expanded, .single { grid-template-columns: minmax(0, 1fr); }
  .single { margin-top: 0; }
  .single section { max-height: none; }
  .expanded section, section:has(details[open]) { max-height: none; }
  .expanded img { max-width: none; max-height: none; }
  .transcript, pre { white-space: pre-wrap; }
  details { margin-top: 14px; }
  summary { color: var(--green); }
  select { width: 100%; margin-top: 8px; padding: 7px; }
  .record { margin-top: 8px; max-height: 28vh; overflow: auto; font-size: 13px; }
  dl, pre { margin: 0; }
  dl { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: 2px 8px; }
  dt { color: var(--muted); }
  dd { margin: 0; font-variant-numeric: tabular-nums; }
  @media (max-width: 680px) {
    .compare { grid-template-columns: minmax(0, 1fr); }
  }
</style>
