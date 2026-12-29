<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';
  import { adminApiPrefix, ApiError, type api, type Localize } from './api';
  import { locationLabel, proofLabel, proofResult } from './knowledge';
  import { label, libraryError, readMaterial, root, type Edition } from './materials';
  import { allowed, batchEligible, validCounts, queueLabel, choiceLabel, choices, guideIssue, guideLimit, reviewChunks, reviewPageSize, reviewPreview, reviewReason, sheetCounts, validGuide,
    type Draft, type SheetFilter, type ReviewChunk, type Sheet, type SheetItem, type SheetPage } from './review-sheets';
  import KnowledgeComparison from './KnowledgeComparison.svelte';
  import MaterialDownload from './MaterialDownload.svelte';

  let { t, request, active, revision, disabled, sheet, epoch, scope, onclose, onsubmit }: {
    t: Localize; request: typeof api; active: Edition; revision: string; disabled: boolean; sheet: Sheet; epoch: number; scope: SheetFilter;
    onclose: (reload: boolean) => void; onsubmit: (parts: ReviewChunk[]) => void;
  } = $props();
  let dialog: HTMLDialogElement, confirmation: HTMLDialogElement, heading: HTMLHeadingElement;
  let preview = $state<HTMLElement>();
  let detail = $state.raw<SheetPage>(), error = $state<unknown>(), failed = $state(false);
  let page = $state(1), retry = $state(0), index = $state(0), leaving = $state(false);
  let snapshot: string | undefined, total: number | undefined;
  let correction = $state('');
  const drafts = new SvelteMap<string, Draft>();
  const seen = new Map<string, number>();
  const path = $derived(root + '/review-sheets/' + encodeURIComponent(sheet.sheetId));
  const pages = $derived(Math.ceil((detail?.total ?? 0) / reviewPageSize));
  const current = $derived(detail?.items[index]);
  const stale = $derived(error instanceof ApiError && [403, 404, 409].includes(error.status));
  const blocked = $derived(disabled || !detail || !!error || sheet.restricted || sheet.conflict || detail.restricted || detail.conflict);
  const selected = $derived([...drafts.values()].filter(item => item.choice !== 'exclude'));
  const invalid = $derived(selected.some(item => item.choice === 'guide' && !validGuide(item.guide)));
  const ready = $derived(!blocked && !!selected.length && !invalid);
  const unanswered = $derived(detail?.items.filter(item =>
    batchEligible(scope, detail!, item) && !drafts.has(item.itemId)) ?? []);

  onMount(() => dialog.showModal());

  $effect(() => {
    void retry;
    const controller = new AbortController(), {signal} = controller;
    const version = active.version;
    const params = new URLSearchParams({ version: String(version), revision, page: String(page), pageSize: String(reviewPageSize) });
    detail = undefined;
    error = undefined;
    index = 0;
    readMaterial<SheetPage>(request, path + '?' + params, signal)
      .then(reply => {
        if (signal.aborted) return;
        if (reply.version !== version || reply.revision !== revision || reply.epoch !== epoch ||
          reply.sheetId !== sheet.sheetId || reply.origin !== sheet.origin || !reply.snapshot ||
          !validCounts(reply.counts, sheet.counts) ||
          (snapshot && (reply.snapshot !== snapshot || reply.total !== total)) ||
          new Set(reply.items.map(item => item.itemId)).size !== reply.items.length ||
          reply.items.some(item => {
            const draft = drafts.get(item.itemId);
            return !item.itemId || (seen.has(item.itemId) && seen.get(item.itemId) !== page) ||
              (draft && draft.choice !== 'exclude' && !allowed(reply, item, draft.choice));
          })) {
          throw new ApiError(409, 'stale_revision', '');
        }
        snapshot = reply.snapshot;
        total = reply.total;
        for (const item of reply.items) seen.set(item.itemId, page);
        detail = reply;
        const target = correction ? reply.items.findIndex(item => item.itemId === correction) : -1;
        if (target >= 0) {
          index = target;
          void tick().then(() => {
            if (signal.aborted) return;
            const row = dialog.querySelector('article.current');
            (row?.querySelector('textarea') ?? row?.querySelector<HTMLInputElement>('input:checked'))?.focus();
          });
        }
      })
      .catch(reason => { if (!signal.aborted) error = reason; });
    return () => controller.abort();
  });

  function choose(item: SheetItem, draft: Draft) {
    if (!detail || blocked || (draft.choice !== 'exclude' && !allowed(detail, item, draft.choice))) return;
    drafts.set(item.itemId, draft);
    correction = '';
    failed = false;
  }

  export function correct(chunk: ReviewChunk) {
    // A 400 identifies the rejected chunk, not an individual field. Start with its first guide.
    correction = (chunk.items.find(item => item.choice === 'guide') ?? chunk.items[0]).itemId;
    page = seen.get(correction) ?? page;
    retry++;
    dialog.showModal();
  }

  function decide(i: number, item: SheetItem, draft: Draft) {
    if (preview && index !== i) preview.scrollTop = 0;
    index = i;
    choose(item, draft);
  }

  function acceptPage() {
    for (const item of unanswered) choose(item, { itemId: item.itemId, choice: 'accept' });
  }

  async function inspect(next: number) {
    index = next;
    await tick();
    if (preview) {
      preview.scrollTop = 0;
      preview.focus();
    }
  }

  function changePage(next: number) {
    if (!detail || invalid || next < 1 || next > pages) return;
    page = next;
    dialog.scrollTop = 0;
    heading.focus();
  }

  function close() {
    dialog.close();
    onclose(stale);
  }

  function ask(exit: boolean) {
    if (exit && (stale || !drafts.size)) return close();
    if (!exit && !ready) return;
    leaving = exit;
    confirmation.showModal();
  }

  function confirm() {
    if (!confirmation.open) return;
    confirmation.close();
    if (leaving) return close();
    if (!ready || !detail) return;
    try {
      const parts = reviewChunks(detail, crypto.randomUUID(), drafts.values());
      dialog.close();
      onsubmit(parts);
    } catch {
      failed = true;
    }
  }
</script>

{#snippet summary()}
  <span>{t('本次审核', 'Selected')} <strong>{selected.length}</strong> / {detail?.total ?? '—'}</span>
  {#each choices as choice}
    <span>{choice === 'accept' ? t('接受', 'Accept') : choice === 'original' ? t('原资料', 'Original') : t('自定义', 'Guide')}
      {selected.filter(item => item.choice === choice).length}</span>
  {/each}
  <span>{t('已排除', 'Excluded')} {drafts.size - selected.length}</span>
{/snippet}

<dialog class="account-dialog sheet" bind:this={dialog} aria-labelledby="sheet-title"
  oncancel={event => { event.preventDefault(); ask(true); }}>
  <header>
    <div>
      <h2 id="sheet-title" tabindex="-1" bind:this={heading}><bdi>{sheet.title}</bdi></h2>
      <p class="quiet">{sheetCounts(detail ?? sheet, t)}</p>
    </div>
    <button class="close" onclick={() => ask(true)}>{t('返回列表', 'Back to list')}</button>
  </header>
  {#if error}
    <p class="feedback error" role="alert">{libraryError(error, t)}
      {#if !stale}<button class="text-action" onclick={() => retry++}>{t('重试', 'Retry')}</button>{/if}
    </p>
  {:else if detail && current}
    {#if blocked}
      <p class="feedback warning" role="status">{t('资料受限、存在冲突或暂不可用，当前仅供核对。',
        'This document is restricted, conflicting or temporarily unavailable. Review is read only.')}</p>
    {/if}
    <div class="tools">
      <span class="quiet">{t('事实审核与公开画面授权相互独立。', 'Fact review and public image permissions are separate.')}</span>
      <button class="accept-page" disabled={blocked || !unanswered.length} onclick={acceptPage}>
        {t('接受本页未选的待处理项', 'Accept undecided items on this page')} · {unanswered.length}
      </button>
    </div>
    {#if detail.counts.deferred || scope !== 'pending'}
      <p class="policy">{t('批量接受仅限「需处理」筛选中允许核准的待处理项。已搁置项保留原件，可按权限逐项处理。',
        'Batch acceptance only covers undecided items in Needs attention. Deferred items keep their originals and can be reviewed individually where permitted.')}</p>
    {/if}
    <div class="pairing">
      <aside bind:this={preview} tabindex="-1" aria-label={t('原件预览', 'Original preview')}>
        {#key current.itemId}
          {@const original = current.original ?? {}}
          <KnowledgeComparison {t} fragment={{ location: current.location, sourceLocation: current.sourceLocation,
            text: original.text ?? '', visual: !!original.visual, records: original.records ?? [] }} src={reviewPreview(adminApiPrefix + path, detail, current)}>
          </KnowledgeComparison>
          {#if original.name}<p><bdi>{original.name}</bdi></p>{/if}
          {#if original.sha256}
            <small class="mono">SHA-256 {original.sha256}</small>
            <MaterialDownload {t} {request} {revision} edition={active} sha256={original.sha256} />
          {/if}
          {#if !original.text && !original.records?.length && !original.visual}
            <p class="quiet">{t('此处没有可预览的原文，请对照原件核查。', 'No text preview is available here. Check the original.')}</p>
          {/if}
        {/key}
        <button class="text-action return" onclick={() => dialog.querySelector<HTMLButtonElement>('article.current button')?.focus()}>
          {t('返回对应事实', 'Back to fact')}
        </button>
      </aside>
      <div class="facts">
        {#each detail.items as item, i (item.itemId)}
          {@const { itemId } = item}
          {@const draft = drafts.get(itemId)}
          {@const location = locationLabel(item, t)}
          {@const editable = choices.some(choice => allowed(detail!, item, choice))}
          <article class:current={index === i} data-queue={item.queue}>
            <div class="row">
              <strong>{(page - 1) * reviewPageSize + i + 1} · {item.queue ? queueLabel(item.queue, t) : label(item.state, t)}</strong>
              <button class="inspect" aria-pressed={index === i} onclick={() => inspect(i)}>
                {t('核对原件', 'Check original')} · <bdi>{location}</bdi>
              </button>
            </div>
            <p class="fact"><bdi>{item.text}</bdi></p>
            {#if itemId === correction}
              <p class="feedback error" role="alert">{t('首批审核内容未通过校验，尚未暂存。请从此处核对选择和指引。',
                'The first batch was invalid and was not staged. Check decisions and guidance starting here.')} · <bdi>{location}</bdi></p>
            {/if}
            {#if item.scope || item.condition}<p>{item.scope}{item.condition ? ' · ' + item.condition : ''}</p>{/if}
            {#if item.proof}<p class="quiet">{proofLabel(item.proof, t)} · {proofResult(item.proof, t)}</p>{/if}
            <p class="basis">{t('证据', 'Evidence')} · {item.basis || t('暂无独立佐证', 'No independent evidence')}</p>
            {#if item.reason}<p class="reason">{reviewReason(item.reason, t)}</p>{/if}
            {#if editable}
              <fieldset disabled={blocked}>
                <legend>{t('审核决定', 'Decision')} · {location}</legend>
                {#each choices as choice}
                  <label>
                    <input type="radio" name={'review-' + itemId} value={choice} checked={draft?.choice === choice}
                      disabled={!allowed(detail, item, choice)}
                      onchange={() => decide(i, item, { itemId, choice })} />
                    {choiceLabel(choice, t)}
                  </label>
                {/each}
                <label class="exclude">
                  <input type="checkbox" checked={draft?.choice === 'exclude'} onchange={event => {
                    if (event.currentTarget.checked) choose(item, { itemId, choice: 'exclude' });
                    else drafts.delete(itemId);
                  }} />
                  {t('本次排除', 'Exclude from this submission')}
                </label>
                {#if draft?.choice === 'guide'}
                  {@const issue = guideIssue(draft.guide)}
                  {#if item.state === 'restricted'}
                    <p class="reason">{t('本次仅申请重新理解，内容继续隔离。', 'This requests reanalysis only. The content stays restricted.')}</p>
                  {/if}
                  <label class="guidance">{t('仅指导模型重新理解此位置，不改原文，不直接进入答案或证据。新观点仍需独立核实。',
                    'Guidance applies only to reanalysis of this location. It does not change the source or become an answer or evidence. New findings require independent verification.')}
                    <textarea rows="3" autocomplete="off" spellcheck="false" value={draft.guide ?? ''}
                      aria-invalid={!!issue} aria-label={t('自定义观点', 'Custom guidance') + ' · ' + location}
                      oninput={event => decide(i, item, {itemId, choice: 'guide', guide: event.currentTarget.value})}></textarea>
                    <span>{t('必填', 'Required')} · {Array.from(draft.guide ?? '').length} / {guideLimit}</span>
                    {#if issue}
                      <span class="reason" role="alert"><bdi>{location}</bdi> · {issue === 'character'
                        ? t('请移除控制字符、格式字符或无效字符。可保留换行和制表符。',
                            'Remove control, formatting or invalid characters. Line breaks and tabs are allowed.')
                        : t('请填写 1 到 1000 字的自定义观点。', 'Enter 1 to 1,000 characters of guidance.')}</span>
                    {/if}
                  </label>
                {:else if draft?.choice === 'original'}
                  <p class="quiet">{t('仅采用可核实的原资料。无文字的图像不会生成替代事实。',
                    'Only verifiable source content can be used. Images without text produce no replacement fact.')}</p>
                {/if}
              </fieldset>
            {/if}
          </article>
        {/each}
      </div>
    </div>
  {:else if detail}
    <p class="empty" role="status">{t('本份资料没有可供核对的事实。', 'No facts to review for this document.')}</p>
  {:else}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
  {#if failed}<p class="feedback error" role="alert">{t('无法准备提交。请检查选项和指引长度。', 'Could not prepare submission. Check the decisions and guidance length.')}</p>{/if}
  <footer>
    {#if pages > 1}
      <div class="pager">
        <button disabled={page <= 1 || invalid} onclick={() => changePage(page - 1)}>{t('上一页', 'Previous')}</button>
        <span aria-live="polite">{page} / {pages}</span>
        <button disabled={page >= pages || invalid} onclick={() => changePage(page + 1)}>{t('下一页', 'Next')}</button>
      </div>
    {/if}
    <div class="summary" aria-live="polite">{@render summary()}</div>
    <button class="primary" disabled={!ready} onclick={() => ask(false)}>{t('提交本份审核', 'Submit review')}</button>
  </footer>
</dialog>

<dialog class="account-dialog" bind:this={confirmation} aria-labelledby="confirm-title">
  <h2 id="confirm-title">{leaving ? t('放弃本次审核？', 'Discard this review?') : t('确认整份提交？', 'Submit this review?')}</h2>
  <p><bdi>{sheet.title}</bdi></p>
  <div class="summary">{@render summary()}</div>
  <p class="quiet">{leaving ? t('离开后将清空所有页的选择和指引。', 'Leaving clears your decisions and guidance on all pages.')
    : t('仅提交本份资料各页已选的决定。未选或排除的事实保持不变。自定义观点只用于重新理解，仍须独立核实。',
        'Only selected decisions across this document’s pages will be submitted. Unselected and excluded facts remain unchanged. Guidance is for reanalysis and requires independent verification.')}</p>
  <div class="actions">
    <button onclick={() => confirmation.close()}>{t('取消', 'Cancel')}</button>
    <button class="primary" disabled={!leaving && !ready} onclick={confirm}>
      {leaving ? t('放弃并返回', 'Discard and return') : t('确认提交', 'Confirm submission')}
    </button>
  </div>
</dialog>

<style>
  dialog { overflow-wrap: anywhere; font-size: 14px; line-height: 1.55; font-variant-numeric: tabular-nums; }
  .sheet { width: min(1240px, calc(100% - 20px)); max-height: 94dvh; padding: 0; }
  header, footer, .tools, .summary, .row, .pager { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
  header, footer, .tools, .row { justify-content: space-between; }
  header, footer, .tools, .pairing { padding: 12px var(--inset); }
  header { border-bottom: 1px solid var(--line); }
  header div { flex: 1 1 20rem; min-width: 0; }
  .tools { padding-bottom: 0; }
  .policy { margin-inline: var(--inset); color: var(--muted); }
  .pairing { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.1fr); gap: 16px; align-items: start; }
  aside, .facts { overflow: auto; max-height: 57dvh; }
  aside:focus-visible, textarea:focus-visible { outline: 2px solid var(--green); outline-offset: -2px; }
  aside, .facts { scroll-padding: 8px; }
  small { display: block; color: var(--muted); }
  article { border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
  article + article { margin-top: 10px; }
  article.current { border-color: var(--green); background: #f6faf7; }
  strong, .inspect { color: var(--green); }
  .inspect { font-size: 13px; max-width: 100%; text-align: left; padding: 6px 8px; }
  p, .summary { margin-top: 6px; }
  .fact, .basis { white-space: pre-wrap; }
  .fact { font-weight: 600; font-size: 15px; }
  .reason { color: #8e440f; }
  fieldset { margin: 10px 0 0; min-width: 0; padding: 8px 0 0; border: 0; border-top: 1px solid var(--line); }
  legend { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  label { display: flex; gap: 7px; align-items: center; padding-block: 5px; }
  label:has(input:disabled), .exclude, .guidance { color: var(--muted); }
  input { flex: none; width: 15px; height: 15px; accent-color: var(--green); }
  .guidance { display: block; font-size: 13px; }
  textarea { width: 100%; border: 1px solid #adbbb3; border-radius: 6px; padding: 8px; margin-top: 6px; font: inherit; resize: vertical; }
  .feedback { margin: 12px var(--inset); }
  footer { background: var(--wash); }
  .summary { font-size: 13px; }
  footer .summary { margin-top: 0; }
  @media (max-width: 760px) {
    .pairing { grid-template-columns: minmax(0, 1fr); }
    aside { max-height: 40dvh; }
    .facts { max-height: none; }
    footer { position: sticky; bottom: 0; }
    .sheet { scroll-padding-bottom: 12rem; }
  }
  @media (max-height: 590px) {
    footer { position: static; }
  }
</style>
