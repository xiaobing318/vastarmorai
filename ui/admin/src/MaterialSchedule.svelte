<script lang="ts">
  import { onMount } from 'svelte';
  import { ApiError, readableError, type api, type Localize } from './api';
  import { label, root, timestamp, type Overview, type Schedule } from './materials';

  let { t, request, overview, busy, onreload }: {
    t: Localize; request: typeof api; overview: Overview | null; busy: boolean;
    onreload: () => Promise<unknown>;
  } = $props();
  const controller = new AbortController(), { signal } = controller;
  let data = $state.raw<Schedule | null>(null), draft = $state<Schedule['settings'] | null>(null);
  let failure = $state<unknown>(null), pending = $state(false), saved = $state(false);
  const hybridStatus = $derived(overview?.hybridStatus);
  const indexProgress = $derived(overview?.indexProgress);
  const progressReason = $derived(hybridStatus !== 'ready' ? indexProgress?.reason : '');
  const vision = $derived(overview?.visionProgress);
  const stale = $derived(failure instanceof ApiError && failure.code === 'stale_revision');
  const rateChanged = $derived(draft?.requestsPerSecond !== data?.settings.requestsPerSecond);
  const rateLocked = $derived(busy && rateChanged);
  const changed = $derived(data && draft && (draft.enabled !== data.settings.enabled
    || draft.dailyAt !== data.settings.dailyAt || draft.hybrid !== data.settings.hybrid
    || draft.maxVersions !== data.settings.maxVersions || draft.idleSeconds !== data.settings.idleSeconds || rateChanged));
  const hybridLabels = $derived({
    disabled: t('已关闭', 'Off'), starting: t('正在启动', 'Starting'),
    waiting: t('等待空闲', 'Waiting for idle'), paused: t('已暂停', 'Paused'),
    building: t('正在构建索引', 'Building index'),
    ready: t('已就绪', 'Ready'), unavailable: t('不可用，已切回常规检索', 'Unavailable, using standard search'),
  });
  const restart = $derived(data && hybridStatus && data.settings.hybrid !== (hybridStatus !== 'disabled'));

  async function load(save = false) {
    if (pending || (save && (!data || !draft || !changed || stale || rateLocked))) return;
    pending = true;
    saved = false;
    failure = null;
    try {
      data = await request<Schedule>(root + '/settings', save ? 'PUT' : 'GET',
        save ? { revision: data?.revision, settings: draft } : undefined, signal);
      draft = { ...data.settings };
      saved = save;
      if (save && !signal.aborted) await onreload();
    } catch (e) {
      if (!signal.aborted) failure = e;
    } finally {
      pending = false;
    }
  }
  onMount(() => {
    void load();
    return () => controller.abort();
  });
</script>

<details class="schedule">
  <summary>
    <span>{t('自动更新', 'Automatic updates')}
      {#if data}
        <strong>{data.settings.enabled ? t('每天 ', 'Daily at ') + data.settings.dailyAt : t('已关闭', 'Off')}</strong>
      {/if}
    </span>
    {#if data?.settings.enabled && overview?.nextAt}
      <span class="quiet">{t('下次运行', 'Next run')} {timestamp(overview.nextAt)}</span>
    {/if}
    {#if data}
      <span class="quiet">{data.settings.requestsPerSecond}{t(' 次请求/秒', data.settings.requestsPerSecond === 1 ? ' request/s' : ' requests/s')}</span>
    {/if}
    {#if hybridStatus}
      <span>{t('混合检索', 'Hybrid search')} <strong>{hybridLabels[hybridStatus]}</strong>
        {#if indexProgress?.total && hybridStatus !== 'disabled'}
          <span class="quiet"> · {indexProgress.done} / {indexProgress.total}</span>
        {/if}
      </span>
    {/if}
    {#if overview?.visionStatus}
      <span>{t('图片识别', 'Image recognition')}
        <strong>{overview.visionStatus === 'unavailable' ? t('不可用', 'Unavailable') : label(overview.visionStatus, t)}</strong>
        {#if vision?.total}<span class="quiet"> · {vision.done} / {vision.total}</span>{/if}
      </span>
    {/if}
    <span class="edit">{t('更新与检索设置', 'Update & search settings')} <i class="chevron"></i></span>
    {#if overview && hybridStatus && hybridStatus !== 'disabled'}
      <span class="embedding quiet">
        <span>{t('嵌入模型', 'Embedding model')} <strong>{overview.embeddingModel || '—'}</strong></span>
        <span>{t('设备', 'Device')} <strong>{overview.embeddingDevice || '—'}</strong></span>
        <span>{t('向量维度', 'Dimensions')} <strong>{overview.embeddingDimensions || t('未知', 'Unknown')}</strong></span>
        {#if overview.embeddingReason && !progressReason?.includes(overview.embeddingReason)}
          <span>{overview.embeddingReason}</span>
        {/if}
        {#if progressReason}<span>{progressReason}</span>{/if}
      </span>
    {/if}
    {#if vision?.reason}<span class="quiet">{vision.reason}</span>{/if}
  </summary>
  <form onsubmit={(event) => { event.preventDefault(); void load(true); }} oninput={() => saved = false}>
    <p class="quiet">{t('按北京时间每日执行。错过时，下次启动补一次。关闭后仍可手动检查或更新。',
      'Runs daily in Beijing time. A missed run is caught up once on restart. Manual checks and updates remain available when off.')}</p>
    <div class="actions">
      {#if draft}
        <label><input type="checkbox" disabled={stale || pending} bind:checked={draft.enabled} />
          {t('启用定时更新', 'Enable schedule')}</label>
        <label class="field">{t('每日时间', 'Daily at')}
          <input type="time" required step="60" disabled={stale || pending} bind:value={draft.dailyAt} />
        </label>
        <label><input type="checkbox" disabled={stale || pending} bind:checked={draft.hybrid} />
          {t('启用混合检索', 'Enable hybrid search')}</label>
        <label class="field">{t('保留版本数', 'Versions to keep')}
          <input type="number" min="1" max="10" step="1" required disabled={stale || pending} bind:value={draft.maxVersions} />
        </label>
        <label class="field">{t('空闲秒数', 'Idle seconds')}
          <input type="number" min="5" max="3600" step="1" required disabled={stale || pending} bind:value={draft.idleSeconds} />
        </label>
        <label class="field">{t('官网请求速率', 'Website request rate')}
          <select disabled={stale || pending || busy} bind:value={draft.requestsPerSecond}>
            <option value={1}>{t('每秒 1 次', '1 request/s')}</option>
            <option value={2}>{t('每秒 2 次（默认）', '2 requests/s (default)')}</option>
          </select>
        </label>
      {/if}
    </div>
    {#if overview?.running}
      <p class="quiet hint">{t('资料任务结束后可调整请求速率。', 'You can change the request rate once the task finishes.')}</p>
      {#if overview.action === 'scheduled' || overview.action === 'update'}
        <p class="quiet hint">{t('如果当前更新由定时任务触发，关闭自动更新会取消本次任务。',
          'Turning off automatic updates cancels an active scheduled run.')}</p>
      {/if}
    {/if}
    <p class="quiet hint">{t('保留 1 至 10 个版本。连续空闲 5 至 3600 秒后才开始构建索引。',
      'Keep 1 to 10 versions. Indexing starts after 5 to 3600 seconds of inactivity.')}</p>
    {#if data && draft && draft.maxVersions > 0 && (draft.maxVersions < data.settings.maxVersions || draft.maxVersions === 1)}
      <p class="feedback warning" role="status">
        {t('下次发布有效更新时将清理超出上限的历史版本，请先导出需要的版本。',
          'The next effective publication removes excess versions. Export any versions you need first.')}
        {#if draft.maxVersions === 1}
          {t('仅保留一个版本时无法回退。', 'Keeping just one version disables rollback.')}
        {/if}
      </p>
    {/if}
    <p class="quiet hint">{t('切换混合检索后需重启整套服务。嵌入模型或索引不可用时采用常规检索。',
      'Restart the service manager after switching search modes. Standard search is used if the embedding model or index is unavailable.')}</p>
    {#if vision}
      <p class="quiet hint">
        {t('图片识别独立于混合检索，优先让出资源给问答和索引。', 'Image recognition runs independently and yields to chat and indexing.')}
        {t('已取消', 'Cancelled')} {vision.cancelled} · {t('已恢复', 'Resumed')} {vision.resumed}
        · {t('未确认释放', 'Unconfirmed releases')} {vision.unreleased}
        {#if vision.cancelled && vision.releaseMs != null} · {t('最近释放耗时', 'Last release')} {vision.releaseMs} ms{/if}
      </p>
    {/if}
    <div class="actions">
      <button type="button" disabled={pending} onclick={() => load()}>
        {changed ? t('放弃修改并重新载入', 'Discard and reload') : t('重新载入', 'Reload')}
      </button>
      <button class="primary" disabled={!changed || !draft?.dailyAt || stale || pending || rateLocked}>{t('保存设置', 'Save settings')}</button>
    </div>
    {#if restart}
      <p class="feedback warning" role="status">{t('设置已保存，重启整套服务后切换检索方式。', 'Saved. Restart the service manager to switch search modes.')}</p>
    {:else if saved}
      <p class="feedback success" role="status">{t('设置已保存。', 'Settings saved.')}</p>
    {/if}
  </form>
</details>
{#if failure}<p class="feedback error" role="alert">{readableError(failure, t)}</p>{/if}

<style>
  .schedule { border-top: 1px solid var(--line); padding: 0 var(--inset); }
  summary, label { display: flex; flex-flow: row wrap; align-items: center; gap: 8px; font-size: 14px; }
  summary { padding-block: 15px; gap: 6px 16px; }
  summary::-webkit-details-marker { display: none; }
  strong { margin-left: 6px; }
  .embedding { display: flex; flex-wrap: wrap; gap: 4px 18px; flex-basis: 100%; overflow-wrap: anywhere; }
  .embedding strong { color: var(--ink); }
  .edit { color: var(--green); font-weight: 600; margin-left: auto; }
  .chevron { margin: 0 3px 2px 5px; }
  details[open] .chevron { transform: rotate(45deg); }
  form { padding: 0 0 18px; }
  .actions { gap: 12px; margin-top: 12px; font-size: 14px; }
  .hint { margin-top: 12px; }
  input[type=checkbox] { accent-color: var(--green); width: 1rem; height: 1rem; margin: 0; }
  input[type=time] { width: auto; }
  input[type=number] { width: 6rem; }
  .feedback { margin: 0 var(--inset) 18px; }
  form .feedback { margin: 14px 0 0; }
</style>
