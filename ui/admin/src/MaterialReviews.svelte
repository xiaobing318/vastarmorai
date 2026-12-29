<script lang="ts">
  import { showMore } from './material-pages';
  import { ApiError, type api, type Localize } from './api';
  import { approvalLabel, locationLabel, proofLabel, proofResult } from './knowledge';
  import { displayEffort } from './material-settings';
  import { canDecide, filterReviews, groupReviews, type ReviewScope } from './material-reviews';
  import KnowledgeReviews from './KnowledgeReviews.svelte';
  import MaterialDownload from './MaterialDownload.svelte';
  import { readMaterial, label, libraryError, root, type Edition, type ReviewDecision, type Reviews } from './materials';

  let { t, request, active, revision, busy, onreview, onrefresh, initial, refreshToken }: {
    t: Localize; request: typeof api; active: Edition; revision: string; busy: boolean;
    onreview: (decision: ReviewDecision) => void; onrefresh: () => Promise<void>; initial: ReviewScope; refreshToken: number;
  } = $props();
  const states = ['approved', 'rejected', 'revoked'] as const;
  let history = $state(false), decisionStatus = $state<typeof states[number]>('approved');
  let items = $state.raw<Reviews['items']>();
  let failure = $state<unknown>(null), refresh = $state(0);
  let search = $state(''), limit = $state(20);
  let selection = $state<string[]>([]), confirmation = $state<HTMLDialogElement>();
  const selectable = $derived(decisionStatus === 'approved');
  const groups = $derived(groupReviews((items ?? []).map(item => item.locator?.startsWith('工作表 ')
    ? { ...item, locator: locationLabel({ location: item.locator }, t) } : item)));
  const filtered = $derived(filterReviews(groups[decisionStatus], search));
  const shown = $derived(filtered.slice(0, limit));
  const chosen = $derived(shown.filter(item => selection.includes(item.id)));

  const disabled = $derived(busy || !canDecide(chosen, 'revoke'));

  function reset() {
    selection = [];
    limit = 20;
  }

  $effect(() => {
    if (!history) return;
    void refresh;
    void refreshToken;
    void revision;
    void active.version;
    confirmation?.close();
    const controller = new AbortController(), { signal } = controller;
    items = undefined;
    failure = null;
    reset();
    readMaterial<Reviews>(request, root + '/reviews', signal)
      .then(result => {
        if (signal.aborted) return;
        if (result.revision !== revision || result.version !== active.version) {
          throw new ApiError(409, 'stale_revision', '');
        }
        items = result.items;
      })
      .catch(error => { if (!signal.aborted) failure = error; });
    return () => controller.abort();
  });

  function submit() {
    if (disabled) return;
    confirmation?.close();
    onreview({ version: active.version, revision, ids: chosen.map(item => item.id), action: 'revoke' });
  }
</script>

{#if !history}
  <KnowledgeReviews {t} {request} {active} {revision} {initial} {onrefresh} origin="official" disabled={busy}
    history={() => history = true} />
{:else}
<section class="reviews panel" aria-label={t('审核历史与撤销', 'History and revocation')}>
  <header class="panel-title">
    <div>
      <h2>{t('审核历史与撤销', 'History and revocation')} · {active.versionName}</h2>
      <p class="quiet">{t('在「已确认」中选择要撤销核准的事实，每次最多 50 项。', 'Under Approved, select up to 50 facts to revoke.')}</p>
    </div>
    <button onclick={() => history = false}>{t('返回资料列表', 'Back to documents')}</button>
    <button disabled={busy || (!items && !failure)} onclick={() => refresh++}>{t('刷新', 'Refresh')}</button>
  </header>
  {#if failure}
    <p class="feedback error" role="alert">{libraryError(failure, t)}</p>
  {:else if items}
    <div class="toolbar">
      <label>{t('审核状态', 'Review status')}
        <select bind:value={decisionStatus} onchange={reset}>
          {#each states as key}
            <option value={key}>{label(key, t)} · {groups[key].length}</option>
          {/each}
        </select>
      </label>
      <label class="field">
        <input type="search" maxlength="512" bind:value={search} oninput={reset}
          placeholder={t('筛选标题、文字、型号或来源', 'Filter by title, text, model or source')}
          aria-label={t('筛选审核记录', 'Filter reviews')} />
      </label>
    </div>
    {#if search.trim() && filtered.length}
      <p class="matches quiet" role="status">{t('匹配记录', 'Matches')} · {filtered.length} / {groups[decisionStatus].length}</p>
    {/if}
    {#if selectable && filtered.length}
      <div class="bar">
        <span aria-live="polite">{t('已选择', 'Selected')} {chosen.length} / 50</span>
        <button class="revoke" {disabled} onclick={() => confirmation?.showModal()}>{t('撤销核准', 'Revoke approval')}</button>
      </div>
    {/if}
    {#each shown as item (item.id)}
      <article>
        <h3 data-page-start tabindex="-1">{item.title}</h3>
        <p class="quiet">{item.path}</p>
        <dl>
          <dt>{t('适用范围', 'Applies to')}</dt><dd>{item.scope || '—'}</dd>
          {#if item.condition}<dt>{t('适用条件', 'Condition')}</dt><dd>{item.condition}</dd>{/if}
          <dt>{t('原件位置', 'Location')}</dt><dd>{item.locator || '—'}</dd>
          {#if item.proof}
            <dt>{t('独立复核', 'Verification')}</dt>
            <dd>{proofLabel(item.proof, t)} · {proofResult(item.proof, t)}
              {#if item.proof.effort} · {displayEffort(item.proof.effort, t)}{/if}</dd>
          {/if}
          <dt>{t('提取方式', 'Method')}</dt><dd>{label(item.method, t)}</dd>
          {#if item.status === 'approved' && (item.method === 'understanding' || item.automatic != null)}
            <dt>{t('核准方式', 'Approval method')}</dt><dd>{approvalLabel(item.automatic === true, t)}</dd>
          {/if}
          <dt>{item.method === 'understanding' ? t('模型候选事实', 'Proposed fact') : t('原件文字', 'Transcription')}</dt>
          <dd class="transcript">{item.text || '—'}</dd>
          <dt>{t('佐证', 'Corroboration')}</dt><dd>{item.basis || t('暂无独立佐证', 'No independent evidence')}</dd>
          <dt>{t('官网原件', 'Official file')}</dt>
          <dd>{item.url}<small class="mono">SHA-256 {item.sha256}</small></dd>
        </dl>
        {#if item.error}<p class="feedback warning">{item.error}</p>{/if}
        <footer>
          <MaterialDownload {t} {request} {revision} edition={active} sha256={item.sha256} />
          {#if selectable}
            <label><input type="checkbox" aria-label={t('选择 ', 'Select ') + item.title + ' ' + item.locator}
              value={item.id} bind:group={selection} disabled={busy || (selection.length >= 50 && !selection.includes(item.id))} />
              {t('选择此项', 'Select item')}</label>
          {/if}
        </footer>
      </article>
    {:else}
      <p class="empty" role="status">
        {t('没有符合条件的审核记录。', 'No matching reviews.')}
      </p>
    {/each}
    {#if filtered.length > limit}
      <button class="text-action" onclick={event => showMore(event.currentTarget, () => limit += 20)}>{t('查看更多', 'Show more')} · {limit} / {filtered.length}</button>
    {/if}
  {:else}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
</section>

<dialog class="account-dialog" bind:this={confirmation} aria-labelledby="review-title">
  <h2 id="review-title">{label('revoke', t)} · {chosen.length} {t('项', 'items')}</h2>
  <p class="quiet">{t('撤销后，使用中和保留版本均会限制对应引用。', 'Revocation restricts this evidence in the active and retained editions.')}</p>
  <ul>{#each chosen as item}
    <li>{item.title} · {item.scope} {#if item.condition}· {item.condition} {/if}· {item.locator}</li>
  {/each}</ul>
  <div class="actions">
    <button onclick={() => confirmation?.close()}>{t('取消', 'Cancel')}</button>
    <button class="primary" {disabled} onclick={submit}>{label('revoke', t)}</button>
  </div>
</dialog>
{/if}

<style>
  .reviews { font-size: 14px; overflow-wrap: anywhere; }
  header, .toolbar, .bar, footer, label:not(.field) {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
  }
  header div { flex: 1 1 24rem; }
  .toolbar, .bar, article { padding: 16px var(--inset); }
  label, .toolbar { min-width: 0; }
  .field { flex: 1 1 15rem; min-width: 0; }
  select, input { max-width: 100%; }
  input[type=checkbox] { width: 17px; height: 17px; accent-color: var(--green); }
  .bar { position: sticky; top: 0; z-index: 1; background: var(--wash); color: var(--green); padding-block: 10px; }
  .feedback, .text-action, .matches { margin: 12px var(--inset); }
  article { border-top: 1px solid var(--line); }
  article .feedback { margin-inline: 0; }
  dl { display: grid; grid-template-columns: minmax(4rem, max-content) minmax(0, 1fr); gap: 8px 20px; line-height: 1.6; }
  dt, small { color: var(--muted); }
  dd { margin: 0; }
  .transcript { white-space: pre-wrap; }
  small { font-size: 12px; display: block; }
  dialog { overflow-wrap: anywhere; }
  ul { padding-left: 18px; max-height: 35vh; overflow: auto; font-size: 14px; }
  @media (max-width: 550px) {
    dl { grid-template-columns: minmax(0, 1fr); gap: 2px; }
    dd { margin-bottom: 6px; }
  }
</style>
