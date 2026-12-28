<script lang="ts">
  import { ApiError, knowledgeRoot, type api, type Localize } from './api';
  import { gapAction, gapReason, localizeLocation, rangeLabel, type TextSource } from './knowledge';
  import { libraryError, readMaterial } from './materials';

  type Page = {
    revision: string; page: number; pageSize: number; official: number; manual: number; total: number;
    items: { source: TextSource; title: string; path: string; dataset: string; location: string;
      member: string; fragment: number; start: number; end: number }[];
  };
  let { t, request, revision }: { t: Localize; request: typeof api; revision: string } = $props();
  let data = $state.raw<Page>(), error = $state<unknown>(), page = $state(1), retry = $state(0);
  $effect(() => {
    void retry;
    const controller = new AbortController(), { signal } = controller;
    const params = new URLSearchParams({ revision, page: String(page), pageSize: '10' });
    error = undefined;
    readMaterial<Page>(request, knowledgeRoot + '/text-gaps?' + params, signal)
      .then(result => {
        if (signal.aborted) return;
        if (result.revision !== revision || result.page !== page) throw new ApiError(409, 'stale_revision', '');
        data = result;
      })
      .catch(reason => { if (!signal.aborted) error = reason; });
    return () => controller.abort();
  });
</script>

{#if error}
  <p class="feedback error" role="alert">{t('待补原文', 'Unreviewed text')} · {libraryError(error, t)}
    <button class="text-action" onclick={() => retry++}>{t('重试', 'Retry')}</button>
  </p>
{:else if data?.total}
  <details class="text-gaps">
    <summary>{t('待补原文', 'Unreviewed text')} · {t('官网', 'Website')} {data.official} · {t('录入', 'Imports')} {data.manual}</summary>
    <p>{gapReason(t)}</p>
    {#if data.official}<p>{gapAction('official', t)}</p>{/if}
    {#if data.manual}<p>{gapAction('manual', t)}</p>{/if}
    {#if data.page === page}
      {#each data.items as item}
        <article>
          <strong>{item.source === 'official' ? t('官网', 'Website') : item.dataset} · {item.title}</strong>
          {#if item.source === 'official'}<small>{item.path}</small>{/if}
          {#if item.member}{item.member} · {/if}
          {t('片段', 'Segment')} {item.fragment + 1} · {localizeLocation(item.location, t)} · {rangeLabel(item.start, item.end, t)}
        </article>
      {/each}
    {:else}
      <p role="status">{t('正在载入…', 'Loading…')}</p>
    {/if}
    {#if data.total > data.pageSize}
      <div class="actions">
        <button disabled={page === 1 || page !== data.page} onclick={() => page--}>{t('上一页', 'Previous')}</button>
        <span aria-live="polite">{page} / {Math.ceil(data.total / data.pageSize)}</span>
        <button disabled={page !== data.page || page * data.pageSize >= data.total} onclick={() => page++}>{t('下一页', 'Next')}</button>
      </div>
    {/if}
  </details>
{:else if !data}
  <p class="quiet" role="status">{t('待补原文', 'Unreviewed text')} · —</p>
{/if}

<style>
  details { border-top: 1px solid var(--line); padding-block: 10px; overflow-wrap: anywhere; }
  summary { color: #875114; font-weight: 650; }
  article { margin-top: 12px; padding-top: 8px; border-top: 1px solid var(--line); }
  strong, small { display: block; }
  strong { color: var(--ink); }
  p { margin-top: 8px; }
</style>
