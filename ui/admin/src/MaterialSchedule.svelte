<script lang="ts">
  import { onMount } from 'svelte';
  import { ApiError, readableError, type api, type Localize } from './api';
  import ReasoningField from './ReasoningField.svelte';
  import MaterialRuntime from './MaterialRuntime.svelte';
  import { canSubmitEfforts, chooseEffort, settingsPatch, unsupportedStage, type SettingGroup } from './material-settings';
  import { materialReader, performanceKeys, presets, root, savedPreset, stages, stageKeys, timestamp, unknownWrite, writeMaterial,
    type Overview, type Preset, type Schedule, type ScheduleSnapshot } from './materials';

  let { t, request, overview, busy, onreload, group = 'shared', offline = false }: {
    t: Localize; request: typeof api; overview: Overview | null; busy: boolean;
    onreload: () => Promise<unknown>; group?: SettingGroup; offline?: boolean;
  } = $props();
  const controller = new AbortController(), { signal } = controller;
  const read = materialReader(signal);
  let data = $state.raw<ScheduleSnapshot | null>(null), draft = $state<Schedule['settings'] | null>(null);
  let preset = $state<Preset>('custom');
  let failure = $state<unknown>(null), pending = $state(false);
  let saved = $state<SettingGroup | null>(null), savedLimits = $state(false);
  const official = $derived(group === 'official');
  const hybridStatus = $derived(overview?.hybridStatus);
  const vision = $derived(overview?.visionProgress);
  const model = $derived(overview?.reasoning);
  let stale = $state(false);
  const disabled = $derived(stale || pending);
  const choices = [...presets, 'custom'] as const;
  const numericKeys = [...performanceKeys, 'maxVersions', 'idleSeconds'] as const;
  type NumericKey = typeof numericKeys[number];
  const ranges = $derived(data && {
    ...data.options.ranges,
    maxVersions: { minimum: 1, maximum: 10 }, idleSeconds: { minimum: 5, maximum: 3600 },
  });
  const fields = $derived({
    requestsPerSecond: [t('官网请求速率', 'Website request rate'), t('次/秒', 'req/s')],
    maxInFlight: [t('最大在途请求数', 'In-flight limit'), t('个', 'requests')],
    parserThreads: [t('解析线程数', 'Parser threads'), t('个', 'threads')],
    networkRetries: [t('网络重试次数', 'Network retries'), t('次', 'retries')],
    maxRoundMinutes: [t('每轮时限', 'Time per round'), t('分钟', 'min')],
    maxRequests: [t('每轮请求上限', 'Requests per round'), t('次', 'requests')],
    maxVersions: [t('保留版本数', 'Versions to keep'), t('个', 'versions')],
    idleSeconds: [t('处理前空闲时间', 'Idle time before processing'), t('秒', 's')],
  });
  const presetNames = $derived({
    conservative: t('保守', 'Conservative'), balanced: t('均衡', 'Balanced'),
    performance: t('高性能', 'High performance'), custom: t('自定义', 'Custom'),
  });
  const patch = $derived(data && draft ? settingsPatch(data.settings, draft, group) : {});
  const changed = $derived(Object.keys(patch).length > 0);
  const other = $derived(official ? 'shared' : 'official');
  const otherChanged = $derived(data && draft && Object.keys(settingsPatch(data.settings, draft, other)).length > 0);
  const performanceChanged = $derived(performanceKeys.some(key => key in patch));
  const canSave = $derived(!disabled && !offline && draft && changed && (official
    ? !!draft.dailyAt && !performanceKeys.some(invalid) && !(busy && performanceChanged)
    : !invalid('maxVersions') && !invalid('idleSeconds') && canSubmitEfforts(patch, draft, model)));
  const restart = $derived(!official && data && hybridStatus && data.settings.hybrid !== (hybridStatus !== 'disabled'));

  let refreshed = '';
  let beforeSave: Overview['reasoning'];
  $effect(() => {
    if (!data || !draft || changed || otherChanged || pending || failure || !model?.ready || refreshed === data.revision) return;
    if (saved && beforeSave === model) return;
    const current = draft;
    if (stages.some(stage => unsupportedStage(stage, current, model) ||
      (model?.savedByStage?.[stage] ?? current[stageKeys[stage]]) !== current[stageKeys[stage]])) {
      refreshed = data.revision;
      void load();
    }
  });

  function invalid(key: NumericKey) {
    if (!draft || !ranges) return true;
    const value = draft[key];
    if (value === 'auto') return key !== 'parserThreads';
    const { minimum, maximum } = ranges[key];
    return !Number.isInteger(value) || value < minimum || value > maximum;
  }

  function choose(name: Preset) {
    if (!data || !draft || busy || disabled) return;
    preset = name;
    if (name !== 'custom') Object.assign(draft, data.options.presets[name]);
    saved = null;
  }

  function presetKey(event: KeyboardEvent, index: number) {
    if (disabled || busy || event.isComposing) return;
    let next = index;
    if (event.key === 'ArrowRight') next = (index + 1) % choices.length;
    else if (event.key === 'ArrowLeft') next = (index + choices.length - 1) % choices.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = choices.length - 1;
    else return;
    event.preventDefault();
    choose(choices[next]);
    document.getElementById('preset-' + choices[next])?.focus();
  }

  function discardPerformance() {
    if (!data || !draft || disabled) return;
    const { settings } = data;
    Object.assign(draft, Object.fromEntries(performanceKeys.map(key => [key, settings[key]])));
    preset = savedPreset(data);
  }

  function setThreadMode(mode: string) {
    if (!data || !draft || busy || disabled) return;
    draft.parserThreads = mode === 'auto' ? 'auto' : data.options.autoThreads;
    preset = 'custom';
    saved = null;
  }

  async function load(save = false) {
    if (pending || (save && !canSave)) return;
    pending = true;
    saved = null;
    failure = null;
    const savingGroup = group, limitsChanged = performanceChanged;
    try {
      if (save && data && draft) {
        const preserved = settingsPatch(data.settings, draft, other);
        const result = await writeMaterial<Schedule>(request, root + '/settings',
          { revision: data.revision, settings: patch }, signal, 'PUT');
        if (signal.aborted) return;
        if (!result?.revision || !result.settings) throw new ApiError(0, 'materials_write_unknown', '');
        beforeSave = model;
        savedLimits = limitsChanged;
        data = { ...result, options: data.options };
        draft = { ...result.settings, ...preserved };
        if (savingGroup === 'official') preset = savedPreset(data);
        saved = savingGroup;
        void onreload();
      } else {
        const result = await read<ScheduleSnapshot>(request, root + '/settings?options=1');
        if (signal.aborted) return;
        if (!result.options) throw new ApiError(503, 'settings_unavailable', '');
        data = result;
        stale = false;
        draft = { ...data.settings };
        preset = savedPreset(data);
      }
    } catch (e) {
      if (!signal.aborted) {
        if (e instanceof ApiError && (e.code === 'stale_revision' || unknownWrite(e))) stale = true;
        failure = e;
      }
    } finally {
      pending = false;
    }
  }
  onMount(() => {
    void load();
    return () => controller.abort();
  });
</script>

{#snippet numberField(key: NumericKey)}
  {#if draft && data && ranges}
    {@const { minimum, maximum } = ranges[key]}
    {@const [title, unit] = fields[key]}
    {@const performance = key !== 'maxVersions' && key !== 'idleSeconds'}
    {@const locked = disabled || (performance && busy)}
    {@const automatic = key === 'parserThreads' && draft.parserThreads === 'auto'}
    {@const error = invalid(key)}
    <div class="field">
      <div class="caption">
        <label for={key}>{title}</label>
        <small id={key + '-range'}>{minimum}–{maximum} {unit}</small>
      </div>
      <div class="entry">
        {#if key === 'parserThreads'}
          <select value={automatic ? 'auto' : 'manual'} disabled={locked}
            aria-label={t('解析线程模式', 'Parser thread mode')} onchange={event => setThreadMode(event.currentTarget.value)}>
            <option value="auto">{t('自动', 'Auto')}</option>
            <option value="manual">{t('手动', 'Manual')}</option>
          </select>
        {/if}
        {#if automatic}
          <input id={key} type="number" disabled value={data.options.autoThreads} aria-describedby={key + '-range'} />
        {:else}
          <input id={key} name={key} type="number" min={minimum} max={maximum} step="1" required
            disabled={locked} bind:value={draft[key]} oninput={() => { if (performance) preset = 'custom'; }}
            aria-invalid={error} aria-describedby={key + (error ? '-error' : '-range')} />
        {/if}
      </div>
      {#if error}
        <small class="invalid" role="alert" id={key + '-error'}>
          {t('请输入 ' + minimum + ' 至 ' + maximum + ' 的整数。', 'Enter a whole number from ' + minimum + ' to ' + maximum + '.')}
        </small>
      {/if}
    </div>
  {/if}
{/snippet}

<details class="schedule panel" open>
  <summary>
    {#if official}
      <span>{t('自动更新', 'Automatic updates')}
        {#if data}
          <strong>{data.settings.enabled ? t('每天 ', 'Daily at ') + data.settings.dailyAt : t('已关闭', 'Off')}</strong>
        {/if}
      </span>
      {#if data?.settings.enabled && overview?.nextAt}
        <span class="quiet">{t('下次运行', 'Next run')} {timestamp(overview.nextAt)}</span>
      {/if}
      {#if data}
        <span class="limits">
          <span>{t('采集性能', 'Collection performance')} <strong>{presetNames[savedPreset(data)]}</strong></span>
          <span>{data.settings.requestsPerSecond} {t('次请求/秒', 'req/s')}</span>
          <span>{t('在途上限', 'In-flight limit')} {data.settings.maxInFlight}</span>
          <span>{t('每轮时限', 'Time per round')} {data.settings.maxRoundMinutes} {t('分钟', 'min')}</span>
        </span>
      {/if}
    {:else}
      <span>{t('官网资料和后台录入共用以下设置', 'Settings for the official site and imports')}</span>
    {/if}
    <i class="chevron"></i>
  </summary>
  <form onsubmit={(event) => { event.preventDefault(); void load(true); }} oninput={() => saved = null}>
    {#if draft && data}
      {#if official}
        <section>
          <h3>{t('更新计划', 'Update schedule')}</h3>
          <div class="actions">
            <label><input name="enabled" type="checkbox" {disabled} bind:checked={draft.enabled} />
              {t('启用定时更新', 'Enable schedule')}</label>
            <label class="field">{t('每日时间', 'Daily at')}
              <input name="dailyAt" type="time" required step="60" {disabled} bind:value={draft.dailyAt} aria-invalid={!draft.dailyAt} />
              {#if !draft.dailyAt}<small class="invalid" role="alert">{t('请选择每日时间。', 'Choose a daily time.')}</small>{/if}
            </label>
            <p class="quiet">{t('按北京时间执行。错过时，下次启动补一次。关闭后仍可手动更新。',
              'Beijing time. Missed runs are caught up once on restart. Manual updates remain available when off.')}</p>
          </div>
        </section>
        <section>
          <div class="heading">
            <h3>{t('采集性能', 'Collection performance')}</h3>
            <div class="presets" role="group" aria-label={t('性能档位', 'Performance preset')}>
              {#each choices as name, index}
                <button type="button" id={'preset-' + name} aria-pressed={preset === name} disabled={disabled || busy}
                  onkeydown={event => presetKey(event, index)} onclick={() => choose(name)}>{presetNames[name]}</button>
              {/each}
            </div>
          </div>
          <p class="quiet hint">{t('保存后从下次采集起生效。提高速率或在途上限会增加网站负载，遇到限流时请降低档位。',
            'Changes apply to the next run. Higher request rates and in-flight limits increase website load. Choose a lower preset if requests are throttled.')}</p>
          <div class="grid">
            {#each performanceKeys as key}
              {@render numberField(key)}
            {/each}
          </div>
          {#if busy}
            <div class="feedback warning" role="status">
              {t('任务结束并确认状态后才能修改采集性能。', 'Performance settings are locked until the task finishes and its status is confirmed.')}
              {#if performanceChanged}
                <button type="button" class="text-action" {disabled} onclick={discardPerformance}>
                  {t('放弃性能修改', 'Discard performance changes')}
                </button>
              {/if}
              {#if overview?.running}
                <p>{t('现在保存其他设置可能中止本次发布。', 'Saving other settings now may interrupt publication for this run.')}
                  {#if overview.action === 'scheduled' || overview.action === 'update'}
                    {t('关闭定时更新会取消正在运行的定时任务。', 'Turning off the schedule cancels an active scheduled run.')}
                  {/if}
                </p>
              {/if}
            </div>
          {/if}
        </section>
      {:else}
        <section>
          <ReasoningField {t} {model} {draft} saved={data.settings} {disabled}
            onchoose={(stage, level) => { if (draft && !disabled) chooseEffort(draft, stage, level, model); saved = null; }} />
        </section>
        <section>
          <h3>{t('版本与检索', 'Versions and search')}</h3>
          <div class="grid">
            {@render numberField('maxVersions')}
            {@render numberField('idleSeconds')}
            <label class="hybrid"><input name="hybrid" type="checkbox" {disabled} bind:checked={draft.hybrid} />
              {t('启用混合检索', 'Enable hybrid search')}</label>
          </div>
          {#if data && draft.maxVersions > 0 && (draft.maxVersions < data.settings.maxVersions || draft.maxVersions === 1)}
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
              {t('图片识别与资料理解独立于混合检索，优先让出资源给问答和索引。', 'Analysis runs independently of hybrid search and yields to chat and indexing.')}
              {t('已取消', 'Cancelled')} {vision.cancelled} · {t('已恢复', 'Resumed')} {vision.resumed}
              · {t('未确认释放', 'Unconfirmed releases')} {vision.unreleased}
              {#if vision.cancelled && vision.releaseMs != null} · {t('最近释放耗时', 'Last release')} {vision.releaseMs} ms{/if}
            </p>
          {/if}
        </section>
        {#if overview?.running}
          <p class="feedback warning">{t('现在保存设置可能中止本次发布。', 'Saving settings now may interrupt publication for this run.')}</p>
        {/if}
      {/if}
    {/if}
    {#if failure}<p class="feedback error" role="alert">{readableError(failure, t)}</p>{/if}
    {#if changed && !stale}
      <p class="quiet pending" role="status">{t('当前分组有未保存的修改。', 'This group has unsaved changes.')}</p>
    {/if}
    {#if otherChanged}
      <p class="quiet">{official ? t('共用设置还有未保存的修改。', 'There are unsaved changes in Shared settings.') :
          t('官网采集设置还有未保存的修改。', 'There are unsaved changes in Collection settings.')}
        {t('本次只保存当前分组。重新载入将放弃两组修改。', 'Saving applies only to this group. Reloading discards changes in both groups.')}</p>
    {/if}
    <div class="form-actions">
      <button type="button" disabled={pending} onclick={() => load()}>
        {changed || otherChanged ? t('放弃修改并重新载入', 'Discard and reload') : t('重新载入', 'Reload')}
      </button>
      <button type="submit" class="primary" disabled={!canSave}>{t('保存设置', 'Save settings')}</button>
    </div>
    {#if saved === group || restart}
      <p class="feedback" class:warning={restart} class:success={!restart} role="status">
        {#if saved === group}{t('设置已保存。', 'Settings saved.')}{/if}
        {#if saved === group && savedLimits}{t('采集性能从下次任务起生效，无需重启。', 'The new limits apply on the next run without a restart.')}{/if}
        {#if restart}{t('重启整套服务后切换检索方式。', 'Restart the service manager to switch search modes.')}{/if}
      </p>
    {/if}
  </form>
</details>
{#if !official}<MaterialRuntime {t} {overview} />{/if}

<style>
  .schedule { border-top: 1px solid var(--line); padding: 0 var(--inset); }
  summary, label { display: flex; flex-flow: row wrap; align-items: center; gap: 8px; font-size: 14px; }
  summary { padding-block: 15px; gap: 6px 16px; }
  summary::-webkit-details-marker { display: none; }
  strong { margin-left: 6px; }
  .limits { display: flex; flex-wrap: wrap; gap: 4px 18px; flex-basis: 100%; overflow-wrap: anywhere; }
  .limits { color: var(--muted); font-variant-numeric: tabular-nums; }
  .limits strong { color: var(--green); }
  .chevron { margin-left: auto; }
  details[open] .chevron { transform: rotate(45deg); }
  form { padding-bottom: 18px; font-size: 14px; }
  section { border-top: 1px solid var(--line); padding-block: 18px; }
  .actions { gap: 10px 24px; margin-top: 10px; }
  .actions p { flex: 1 1 18rem; }
  .heading, .caption { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .presets { display: flex; flex-wrap: wrap; gap: 4px; }
  .presets button { padding: 7px 14px; color: var(--muted); }
  .presets button[aria-pressed=true] { color: var(--green); border-color: #8db79a; background: var(--wash); font-weight: 680; }
  .hint { margin-top: 8px; }
  .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px 24px; margin-top: 14px; }
  .entry { display: flex; gap: 8px; }
  .entry input { width: 100%; font-variant-numeric: tabular-nums; }
  .entry select { flex: none; }
  .caption { gap: 2px 8px; }
  .caption small, .invalid { color: var(--muted); font-size: 13px; font-weight: 450; }
  .invalid { color: #8a2c24; }
  input[aria-invalid=true] { border-color: #a23532; }
  .hybrid { align-self: end; min-height: 42px; }
  input[type=checkbox] { accent-color: var(--green); width: 1rem; height: 1rem; margin: 0; }
  input[type=time] { width: auto; }
  .feedback { margin: 0 var(--inset) 18px; }
  form .feedback { margin: 14px 0 0; }
  .pending { color: #835319; }
  .form-actions { border-top: 1px solid var(--line); padding-top: 16px; margin: 0; }
  @media (max-width: 980px) {
    .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hybrid { min-height: auto; }
  }
  @media (max-width: 630px) {
    .grid { grid-template-columns: minmax(0, 1fr); }
    .presets { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); width: 100%; }
    .presets button { padding-inline: 6px; }
  }
</style>
