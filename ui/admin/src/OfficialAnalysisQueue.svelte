<script lang="ts">
  import { onMount } from 'svelte';
  import { knowledgeRoot, type api, type Localize } from './api';
  import { locationLabel, type OfficialWait } from './knowledge';
  import { readMaterial, libraryError, type Edition } from './materials';
  import SummaryRetry from './SummaryRetry.svelte';

  let { t, request, revision, edition, disabled }: {
    t: Localize; request: typeof api; revision: string; edition: Edition; disabled: boolean;
  } = $props();
  interface Page { count: number; total: number; page: number; pageSize: number; items: OfficialWait[] }

  let open = $state(true), page = $state(1), update = $state(0), submitted = $state(false);
  let snapshot = $state.raw<{ revision: string; data: Page }>(), error = $state<unknown>();
  const result = $derived(snapshot?.revision === revision ? snapshot.data : undefined);
  let selected = $state.raw<{ wait: OfficialWait; revision: string; edition: Edition }>();
  let loading = false;

  onMount(() => {
    const timer = window.setInterval(() => {
      if (open && !document.hidden && !loading && !selected) update++;
    }, 10000);
    return () => window.clearInterval(timer);
  });
  $effect(() => {
    if (!open) return;
    void update;
    const controller = new AbortController(), { signal } = controller;
    const query = new URLSearchParams({ revision, page: String(page), pageSize: '20' });
    loading = true;
    readMaterial<Page>(request, knowledgeRoot + '/official-wait?' + query, signal)
      .then(items => {
        if (signal.aborted) return;
        if (!items.items.length && page > 1) page = 1;
        else snapshot = { revision, data: items };
        error = undefined;
      })
      .catch(e => { if (!signal.aborted) error = e; })
      .finally(() => { if (!signal.aborted) loading = false; });
    return () => controller.abort();
  });

  function refresh() {
    snapshot = undefined;
    error = undefined;
    update++;
  }
</script>

<details class="analysis-queue" bind:open>
  <summary>{t('理解核查', 'Analysis review')} · {t('待理解与已跳过', 'Pending and skipped')}</summary>
  {#if open}
    <header>
      {#if result && !error}
        <strong>{t('待理解', 'Pending analysis')} {result.count} · {t('已跳过', 'Skipped')} {result.total - result.count}</strong>
      {:else if !error}
        <span role="status">{t('正在载入…', 'Loading…')}</span>
      {/if}
      <button class="text-action" onclick={refresh}>{t('刷新', 'Refresh')}</button>
    </header>
    {#if submitted}<p class="feedback success" role="status">{t('已提交这份资料。', 'Submitted this material.')}</p>{/if}
    {#if error}
      <p class="feedback error" role="alert">{libraryError(error, t)}</p>
    {:else if result}
      {#each result.items as wait (wait.id)}
        <div class="record">
          <div>
            <strong>{wait.name}</strong> · {locationLabel(wait, t)}
            <p class="quiet">{wait.skipped ? t('已跳过 · 模型判定无有效信息', 'Skipped · Model found no information') :
              wait.reason === 'isolated' ? t('待理解 · 隔离后无可用摘要', 'Pending analysis · No usable summary after filtering') :
              t('待理解 · 未获得有效摘要', 'Pending analysis · No usable summary')} · {t('已尝试', 'Attempts')} {wait.attempts}</p>
          </div>
          <button disabled={disabled} onclick={() => { selected = { wait, revision, edition }; submitted = false; }}>
            {t('核查原件', 'Review original')}
          </button>
        </div>
      {:else}
        <p class="quiet">{t('当前服务版本没有待核查的官网资料。', 'No official materials need review in the active version.')}</p>
      {/each}
      {#if result.total > result.pageSize}
        <div class="actions">
          <button disabled={page === 1} onclick={() => { page--; refresh(); }}>{t('上一页', 'Previous')}</button>
          {page} / {Math.ceil(result.total / result.pageSize)}
          <button disabled={page * result.pageSize >= result.total} onclick={() => { page++; refresh(); }}>{t('下一页', 'Next')}</button>
        </div>
      {/if}
    {/if}
  {/if}
</details>

{#if selected}
  {@const target = selected}
  <SummaryRetry {t} {request} {target} {disabled}
    stale={revision !== target.revision || !result?.items.some(item => item.id === target.wait.id)}
    onclose={ok => { selected = undefined; submitted = ok; refresh(); }} />
{/if}

<style>
  details { padding: 12px var(--inset); border-top: 1px solid var(--line); font-size: 14px; overflow-wrap: anywhere; }
  summary { color: var(--green); font-weight: 600; }
  header, .record { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; padding-block: 8px; }
  .record { border-top: 1px solid var(--line); }
  .record > div { flex: 1 1 16rem; min-width: 0; }
</style>
