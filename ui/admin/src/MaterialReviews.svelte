<script lang="ts">
  import { showMore } from './material-pages';
  import { ApiError, type api, type Localize } from './api';
  import { approvalLabel, locationLabel, proofLabel, proofResult } from './knowledge';
  import { displayEffort } from './material-settings';
  import { canDecide, filterReviews, groupReviews, reviewScopes, type ReviewFilter } from './material-reviews';
  import MaterialDownload from './MaterialDownload.svelte';
  import { readMaterial, label, libraryError, root, type Edition, type Overview, type ReviewDecision, type Reviews } from './materials';

  let { t, request, active, revision, busy, onreview, counts, decisionStatus = $bindable('pending') }: {
    t: Localize; request: typeof api; active: Edition; revision: string; busy: boolean;
    onreview: (decision: ReviewDecision) => void; counts: Overview['reviewCounts']; decisionStatus: ReviewFilter;
  } = $props();
  const states: ReviewFilter[] = [...reviewScopes, 'approved', 'rejected', 'revoked'];
  let items = $state.raw<Reviews['items']>();
  let failure = $state<unknown>(null), refresh = $state(0);
  let search = $state(''), limit = $state(20);
  let selection = $state<string[]>([]), confirmation = $state<HTMLDialogElement>();
  let action = $state<ReviewDecision['action']>('approve');
  const open = $derived(decisionStatus === 'pending' || decisionStatus === 'unverified');
  const selectable = $derived(open || decisionStatus === 'approved');
  const groups = $derived(groupReviews((items ?? []).map(item => item.locator?.startsWith('工作表 ')
    ? { ...item, locator: locationLabel({ location: item.locator }, t) } : item)));
  const stale = $derived(counts && (counts.pending !== groups.pending.length + groups.unverified.length ||
    (counts.unverifiedCount != null && counts.unverifiedCount !== groups.unverified.length)));
  const filtered = $derived(filterReviews(groups[decisionStatus], search));
  const shown = $derived(filtered.slice(0, limit));
  const chosen = $derived(shown.filter(item => selection.includes(item.id)));

  function disabled(next: ReviewDecision['action']) {
    return busy || !canDecide(chosen, next);
  }

  function reset() {
    selection = [];
    limit = 20;
  }

  $effect(() => {
    void refresh;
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

  function confirm(next: ReviewDecision['action']) {
    if (disabled(next)) return;
    action = next;
    confirmation?.showModal();
  }
  function submit() {
    if (disabled(action)) return;
    confirmation?.close();
    onreview({ version: active.version, revision, ids: chosen.map(item => item.id), action });
  }
</script>

<section class="reviews panel" aria-label={t('证据审核', 'Evidence review')}>
  <header class="panel-title">
    <div>
      <h2>{t('证据审核', 'Evidence review')} · {active.versionName}</h2>
      <p class="quiet">{t('后台会独立重读原件，逐条复核候选事实。你可以核对暂缓项，也可以在“已确认”中撤销核准。每次最多选择 50 项。',
        'The service independently checks each proposed fact against the original. You can review deferred items or revoke approvals under Approved. Select up to 50 items.')}</p>
    </div>
    <button disabled={busy || (!items && !failure)} onclick={() => refresh++}>{t('刷新', 'Refresh')}</button>
  </header>
  {#if failure}
    <p class="feedback error" role="alert">{libraryError(failure, t)}</p>
  {:else if items}
    {#if stale}
      <p class="feedback warning" role="status">{t('待审核队列已变化。刷新可查看最新候选，当前勾选将清空。',
        'New queue available. Refreshing clears the current selection.')}</p>
    {/if}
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
    {#if decisionStatus === 'unverified' && filtered.length}
      <p class="feedback warning">{t('缺少独立复核记录，不能核准。可拒绝不正确的候选，或等待后台完成复核。',
        'Verification is missing. Approval is unavailable. Reject incorrect candidates or wait for verification.')}</p>
    {/if}
    {#if search.trim() && filtered.length}
      <p class="matches quiet" role="status">{t('匹配记录', 'Matches')} · {filtered.length} / {groups[decisionStatus].length}</p>
    {/if}
    {#if selectable && filtered.length}
      <div class="bar">
        <span aria-live="polite">{t('已选择', 'Selected')} {chosen.length} / 50</span>
        <div class="actions">
          {#if open}
            <button class="reject" disabled={disabled('reject')} onclick={() => confirm('reject')}>{t('拒绝', 'Reject')}</button>
            <button class="primary" disabled={disabled('approve')} onclick={() => confirm('approve')}>{t('确认并发布', 'Approve and publish')}</button>
          {:else}
            <button class="revoke" disabled={disabled('revoke')} onclick={() => confirm('revoke')}>{t('撤销核准', 'Revoke approval')}</button>
          {/if}
        </div>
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
        {#if item.status === 'pending' && item.deferred}
          <p class="feedback warning">{t('暂缓核准', 'Approval deferred')} · {item.deferred}</p>
        {/if}
        {#if decisionStatus === 'unverified'}
          <p class="feedback warning">{t('此项待补复核，不能核准。', 'Verification pending. Approval unavailable.')}</p>
        {/if}
        {#if item.error}
          <p class="feedback warning">{item.error} {#if decisionStatus === 'pending'}{t('此项无法确认。', 'Approval unavailable.')}{/if}</p>
        {/if}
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
        {#if decisionStatus === 'pending' && !search.trim() && groups.unverified.length}
          <button class="text-action" data-review="unverified" onclick={() => { reset(); decisionStatus = 'unverified'; }}>
            {t('查看待补复核的候选', 'View candidates awaiting verification')} · {groups.unverified.length}
          </button>
        {/if}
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
  <h2 id="review-title">{label(action, t)} · {chosen.length} {t('项', 'items')}</h2>
  <p class="quiet">
    {#if action === 'approve'}
      {t('请确认每项文字和适用范围均与官网原件一致。发布后，问答将能引用这些内容。',
        'Check each statement and its scope against the official file. Published evidence can be used in answers.')}
    {:else if action === 'reject'}
      {t('拒绝后，这些候选将不能用于回答。', 'Rejected proposals will be excluded from answers.')}
    {:else}
      {t('撤销后，使用中和保留版本均会限制对应引用。', 'Revocation restricts this evidence in the active and retained editions.')}
    {/if}
  </p>
  <ul>{#each chosen as item}
    <li>{item.title} · {item.scope} {#if item.condition}· {item.condition} {/if}· {item.locator}</li>
  {/each}</ul>
  <div class="actions">
    <button onclick={() => confirmation?.close()}>{t('取消', 'Cancel')}</button>
    <button class="primary" disabled={disabled(action)} onclick={submit}>{label(action, t)}</button>
  </div>
</dialog>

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
