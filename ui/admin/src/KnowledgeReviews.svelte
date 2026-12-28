<script lang="ts">
  import { showMore } from './material-pages';
  import type { Localize } from './api';
  import type { ReviewScope } from './material-reviews';
  import { reviewable, type Entry } from './knowledge';

  let { t, entries, initial, open }: { t: Localize; entries: Entry[]; initial?: ReviewScope; open: (id: string) => void } = $props();
  let search = $state(''), limit = $state(20);
  let scope = $derived<string>(initial === 'pending' ? 'review' : initial ?? 'open');
  const term = $derived(search.trim().normalize('NFC').toLowerCase());
  const matching = $derived(entries.filter(item => (scope === 'all' ||
    (scope === 'open' ? item.pending > 0 : scope === 'review' ? reviewable(item) > 0 : !!item.unverifiedCount)) &&
    [item.dataset, item.name].some(name => name.toLowerCase().includes(term))));
</script>

<header>
  <div>
    <h2>{t('录入资料审核', 'Review imported materials')}</h2>
    <p class="quiet">{t('跨资料集核对原件。选择全部资料可查看已核准事实并撤销核准。',
      'Check originals across collections. Choose all materials to inspect and revoke previous approvals.')}</p>
  </div>
  <div class="filters">
    <input type="search" aria-label={t('筛选录入资料', 'Filter imports')} bind:value={search} oninput={() => limit = 20}
      placeholder={t('资料集或名称', 'Collection or name')} />
    <select aria-label={t('审核范围', 'Review scope')} bind:value={scope} onchange={() => limit = 20}>
      <option value="open">{t('待处理', 'Open items')}</option>
      <option value="review">{t('待审核', 'Pending review')}</option>
      <option value="unverified">{t('待补复核', 'Awaiting verification')}</option>
      <option value="all">{t('全部资料', 'All materials')}</option>
    </select>
  </div>
</header>
{#each matching.slice(0, limit) as item (item.id)}
  <article>
    <div><strong data-page-start tabindex="-1">{item.name}</strong><p class="quiet">{item.dataset}</p></div>
    <span>{t('待审核', 'Pending')} {reviewable(item)}</span>
    {#if item.unverifiedCount}
      <span>{t('待补复核，不能核准', 'Verification missing, approval unavailable')} {item.unverifiedCount}</span>
    {/if}
    {#if item.unreviewedTextCount}<span>{t('待补原文', 'Unreviewed text')} {item.unreviewedTextCount}</span>{/if}
    <button aria-haspopup="dialog" onclick={() => open(item.id)}>{t('核查原件', 'Review original')}</button>
  </article>
{:else}
  <p class="empty">{t('没有符合条件的录入资料。', 'No matching imports.')}</p>
{/each}
{#if matching.length > limit}
  <button class="text-action" onclick={event => showMore(event.currentTarget, () => limit += 20)}>{t('查看更多', 'Show more')} · {limit} / {matching.length}</button>
{/if}

<style>
  header, article, .filters { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
  header { justify-content: space-between; margin-bottom: 16px; }
  article { border-top: 1px solid var(--line); padding-block: 14px; }
  article > div { flex: 1 1 15rem; min-width: 0; }
  input { padding: 10px 12px; border: 1px solid #c4d0c8; border-radius: 6px; max-width: 100%; }
  .filters { min-width: 0; }
</style>
