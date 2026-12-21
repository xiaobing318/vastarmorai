<script lang="ts">
  import { onMount } from 'svelte';
  import { type api, type Localize } from './api';
  import { bytes, editionHint, label, libraryError, root, timestamp, type Edition, type Library, type Overview } from './materials';
  import MaterialSchedule from './MaterialSchedule.svelte';
  import MaterialBrowser from './MaterialBrowser.svelte';
  import MaterialHistory from './MaterialHistory.svelte';
  import MaterialVersions from './MaterialVersions.svelte';
  import MaterialDownload from './MaterialDownload.svelte';

  let { t, request, onreload }: {
    t: Localize; request: typeof api; onreload: () => Promise<unknown>;
  } = $props();
  let status = $state.raw<Overview | {available: false} | null>(null);
  const data = $derived(status?.available ? status : null);
  let polling = false, attempt = 0;
  let readError = $state<unknown>(null), commandError = $state<unknown>(null);
  let submitting = $state(false), completed = $state(false);
  let view = $state<'browse' | 'versions' | 'history'>('browse');
  let library = $state.raw<Library>();
  // A null pin follows publications, an explicit version stays fixed until the user changes it.
  let pinned = $state.raw<Edition | null>(null);
  const active = $derived(library?.items.find(item => item.version === library?.version));
  const latest = $derived(library?.items.find(item => item.version === library?.latestVersion));
  const selected = $derived(pinned === null ? latest : library?.items.find(item => item.version === pinned?.version));
  let revision = $state(0);
  const busy = $derived(!!readError || submitting || !!data?.running);
  const controller = new AbortController();
  let dialog = $state<HTMLDialogElement>();
  let target = $state.raw<{ from: Edition; to: Edition; snapshot: Library }>();

  async function poll(afterCommand = false) {
    const id = ++attempt;
    polling = true;
    try {
      const { signal } = controller;
      let result = await request<typeof status>(root + '/status', 'GET', undefined, signal);
      if (id !== attempt || signal.aborted) return;
      let versions = library;
      if (result?.available && versions?.revision !== result.revision) {
        versions = await request<Library>(root + '/versions', 'GET', undefined, signal);
        if (id !== attempt || signal.aborted) return;
        if (versions.revision !== result.revision) {
          // Publication may have committed between the two reads. Never combine different snapshots.
          result = await request<typeof status>(root + '/status', 'GET', undefined, signal);
          if (id !== attempt || signal.aborted) return;
          if (result?.available && versions.revision !== result.revision) return;
        }
      }
      library = result?.available ? versions : undefined;
      if (result?.available && !result.running && (afterCommand || data?.running)) {
        completed = true;
        revision++;
      }
      status = result;
      readError = null;
    } catch (e) {
      if (id === attempt && !controller.signal.aborted) readError = e;
    } finally {
      if (id === attempt) polling = false;
    }
  }
  onMount(() => {
    function refresh() {
      if (!document.hidden && !polling && !submitting) void poll();
    }
    void poll();
    const timer = window.setInterval(refresh, 5000);
    document.addEventListener('visibilitychange', refresh);
    return () => {
      controller.abort();
      document.removeEventListener('visibilitychange', refresh);
      window.clearInterval(timer);
    };
  });

  async function run(action: 'check' | 'update' | 'rollback') {
    if (busy || !data || (action === 'rollback' && !target)) return;
    submitting = true;
    completed = false;
    commandError = null;
    try {
      const body = action === 'rollback' && target ? {
        version: target.from.version, targetVersion: target.to.version, revision: target.snapshot.revision,
      } : {};
      await request(root + '/' + action, 'POST', body, controller.signal);
      if (!controller.signal.aborted) await poll(true);
    } catch (e) {
      if (!controller.signal.aborted) {
        commandError = e;
        await poll();
      }
    } finally {
      submitting = false;
    }
  }
  async function settingsChanged() {
    await Promise.all([poll(), onreload()]);
  }
  function browse(version: number) {
    const item = library?.items.find(item => item.version === version);
    if (item) pinned = item === latest ? null : item;
  }
  function confirmRollback(item: Edition) {
    if (busy || !active || !library || active.version === item.version) return;
    target = { from: active, to: item, snapshot: library };
    dialog?.showModal();
  }
</script>

{#snippet edition(item: Edition, snapshot: Library)}
  {@const hint = editionHint(item, snapshot.items, t)}
  {item.versionName}{#if hint} <small>{hint}</small>{/if}
{/snippet}

<div class="materials">
  <header class="page-heading">
    <div>
      <h1>{t('资料库', 'Materials')}</h1>
      <p>{t('检查只生成差异报告。立即更新会发布通过核验的官网资料。', 'A check reports changes only. Update now publishes verified website content.')}</p>
    </div>
    {#if data}
      <div class="actions">
        <button disabled={busy} onclick={() => run('check')}>{label('check', t)}</button>
        <button class="primary" disabled={busy} onclick={() => run('update')}>{t('立即更新', 'Update now')}</button>
      </div>
    {/if}
  </header>
  {#if readError}
    <div class="feedback error" role="alert">
      {libraryError(readError, t)} <button class="text-action" onclick={() => poll()}>{t('重试', 'Retry')}</button>
    </div>
  {/if}
  {#if commandError}
    <p class="feedback error" role="alert">
      {libraryError(commandError, t)}
    </p>
  {/if}
  {#if status}
    <section class="panel" aria-label={t('资料概览', 'Overview')}>
      {#if data && library && active && latest}
        <dl>
          <div class="edition">
            <dt>{t('当前服务版本', 'Active version')}</dt>
            <dd>{@render edition(active, library)}</dd>
          </div>
          <div class="edition">
            <dt>{t('最新创建版本', 'Newest version')}</dt>
            <dd>{@render edition(latest, library)}</dd>
          </div>
          <div>
            <dt>{t('资料总数', 'Documents')}</dt>
            <dd>{active.documentCount}
              {#if active.restrictedCount}<small>{t('受限 ', 'Restricted ')}{active.restrictedCount}</small>{/if}
            </dd>
          </div>
          <div>
            <dt>{t('原件容量', 'Stored originals')}</dt>
            <dd>{bytes(active.assetBytes)} <small>{active.assetCount}{t(' 份', ' files')}</small></dd>
          </div>

        </dl>
      {:else}
        <p class="unavailable quiet">{t('内置资料库暂不可用。请检查资料服务是否启动并使用内置资料库。',
          'The built-in library is unavailable. Check that a running Materials service uses this library.')}</p>
      {/if}
      <MaterialSchedule {t} {request} overview={data} {busy} onreload={settingsChanged} />
    </section>
  {:else if !readError}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}

  {#if data && library}
    {#if data.localChanges?.length}
      <details class="feedback warning">
        <summary>{t('检测到本地资料差异，请核对迁移记录。', 'Local changes detected. Check the migration report.')} · {data.localChanges.length}</summary>
        <ul>{#each data.localChanges as path}<li>{path}</li>{/each}</ul>
      </details>
    {/if}
    {#if data.running}
      {@const progress = data.progress}
      <div class="feedback success actions" role="status">
        <span class="status running"><span></span>{label(data.action || 'running', t)}</span>
        {#if progress.phase}{label(progress.phase, t)}{/if}
        {#if progress.done != null}
          {progress.done}{#if progress.total} / {progress.total}{/if}
        {/if}
        {#if progress.bytes} · {bytes(progress.bytes)}{/if}
      </div>
    {:else if data.error || completed}
      <div class="feedback" class:warning={data.error} class:success={!data.error} role="status">
        {data.error || t('任务结束，报告已保存。', 'Task finished. Report saved.')}
        {#if view !== 'history'}
          <button class="text-action" onclick={() => view = 'history'}>{t('查看更新历史', 'View history')}</button>
        {/if}
      </div>
    {/if}
    <div class="selection">
      <label>
        {t('浏览版本', 'Browse version')}
        <select value={pinned?.version ?? library.latestVersion} onchange={event => browse(Number(event.currentTarget.value))}>
          {#if pinned && !selected}
            <option value={pinned.version} disabled>{pinned.versionName} · {t('已轮换', 'Expired')}</option>
          {/if}
          {#each library.items as item (item.version)}
            {@const hint = editionHint(item, library.items, t)}
            <option value={item.version}>{item.versionName}{hint ? ' · ' + hint : ''}
              {item === latest ? t(' · 最新', ' · Latest') : ''}{item === active ? t(' · 使用中', ' · Active') : ''}</option>
          {/each}
        </select>
      </label>
      <span class="quiet">{t('最近检查 · 北京时间', 'Last check · Beijing time')} {data.lastCheckedAt ? timestamp(data.lastCheckedAt) : t('暂无记录', 'No checks yet')}</span>
    </div>
    {#if !selected}
      <p class="feedback warning" role="alert">{t('所选资料版本已轮换，请重新选择。', 'The selected version has expired. Choose another version.')}</p>
    {/if}
    <div class="switcher">
      <div role="group" aria-label={t('资料库视图', 'Library view')}>
        <button aria-pressed={view === 'browse'} onclick={() => view = 'browse'}>{t('资料浏览', 'Browse')}</button>
        <button aria-pressed={view === 'versions'} onclick={() => view = 'versions'}>{t('资料版本', 'Versions')}</button>
        <button aria-pressed={view === 'history'} onclick={() => view = 'history'}>{t('更新记录', 'History')}</button>
      </div>
      <MaterialDownload {t} {request} revision={library.revision} edition={selected} {latest} disabled={busy} />
    </div>
    {#if view === 'history'}
      <MaterialHistory {t} {request} {data} {revision} items={library.items} />
    {:else if view === 'versions'}
      <MaterialVersions {t} {library} {busy} activate={confirmRollback} browse={item => {
        browse(item.version);
        view = 'browse';
      }} />
    {:else if selected}
      {#key selected.version + '/' + library.revision}
        <MaterialBrowser {t} {request} data={selected} revision={library.revision} />
      {/key}
    {/if}
  {/if}
</div>

<dialog class="account-dialog" bind:this={dialog} aria-labelledby="rollback-title">
  <h2 id="rollback-title">{t('切换服务版本', 'Switch active version')}</h2>
  {#if target}
    <p class="impact">{t('将问答资料从', 'Switch live answers from')} {@render edition(target.from, target.snapshot)}
      {t('切换至', 'to')} {@render edition(target.to, target.snapshot)}{t('。已失效的事实仍受限制。', '. Restrictions on invalidated facts remain in place.')}</p>
    <div class="actions">
      <button onclick={() => dialog?.close()}>{t('取消', 'Cancel')}</button>
      <button class="primary" disabled={busy || !data} onclick={() => { dialog?.close(); void run('rollback'); }}>
        {t('确认切换', 'Confirm switch')}
      </button>
    </div>
  {/if}
</dialog>

<style>
  .materials { --inset: clamp(16px, 2.1vw, 26px); }
  .page-heading, .switcher { flex-wrap: wrap; }
  .materials > .feedback { margin: 14px 0; }
  ul { max-height: 15rem; overflow-y: auto; padding-left: 18px; }
  .unavailable { padding: var(--inset); }
  dl { display: grid; grid-template-columns: 1.5fr 1.5fr 1fr 1fr; margin: 0; padding: var(--inset) 0; }
  dl div { padding-inline: var(--inset); }
  dl div + div { border-left: 1px solid var(--line); }
  dt, small { font-size: 13px; color: var(--muted); font-weight: 460; }
  dd { margin: 6px 0 0; font-size: clamp(18px, 2vw, 24px); font-weight: 650; font-variant-numeric: tabular-nums; }
  dd small { display: inline-block; margin-left: 4px; }
  .edition dd { font-size: 16px; margin-top: 10px; overflow-wrap: anywhere; }
  .selection, .selection label { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 14px; }
  .selection { margin-top: 24px; justify-content: space-between; }
  .selection label, select { max-width: 100%; }
  .selection label { font-weight: 600; }
  select { font-weight: 450; font-variant-numeric: tabular-nums; }
  .switcher { margin: 12px 0; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .switcher button { padding: 8px 12px; font-size: 14px; border: none; background: none; color: var(--muted); }
  .switcher button[aria-pressed=true], .switcher button:hover { background: #e4f0e7; color: var(--green); }
  .switcher button[aria-pressed=true] { font-weight: 680; }
  @media (max-width: 1080px) {
    dl { grid-template-columns: 1fr 1fr; row-gap: 20px; }
    dl div:nth-child(3) { border: none; }
    dd small { display: block; margin: 4px 0; }
    .edition dd { font-size: 15px; }
    .switcher button { padding: 8px; }
  }
  @media (max-width: 600px) {
    dl { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 0; }
    dl .edition { grid-column: 1 / -1; border: 0; }
    .edition dd { margin-top: 3px; }
    .selection label { width: 100%; }
    select { width: 100%; }
  }
</style>
