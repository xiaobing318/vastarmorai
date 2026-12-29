<script lang="ts">
  import { readableError, type Localize } from './api';
  import type { MonitorSettings, MonitorValues } from './resources';

  let { t, config, save, recheck, checking = false, unavailable = false }: {
    t: Localize;
    config: MonitorSettings;
    unavailable?: boolean;
    checking?: boolean;
    recheck: () => void;
    save: (settings: MonitorValues, revision: string) => Promise<void>;
  } = $props();

  type Draft = { windowMinutes?: number; seconds?: number; revision: string };
  let draft = $state.raw<Draft>();
  let saving = $state(false);
  let saved = $state<string>();
  let error = $state.raw<unknown>();

  function from(values: MonitorValues): Draft {
    return { windowMinutes: values.windowMinutes, seconds: values.intervalMs / 1000, revision: config.revision };
  }

  const fields = $derived(draft ?? from(config.settings));
  const conflict = $derived(fields.revision !== config.revision);
  const changedOnDisk = $derived(config.revision !== config.activeRevision);
  const blocked = $derived(saving || checking || unavailable || config.invalid);
  const ranges = $derived(config.ranges);

  function edit(next?: Draft) {
    draft = next;
    saved = undefined;
    error = undefined;
  }

  async function submit(event: SubmitEvent) {
    event.preventDefault();
    const { seconds, windowMinutes, revision } = fields;
    if (blocked || conflict || (!draft && !changedOnDisk) || seconds == null || windowMinutes == null) return;
    saving = true;
    error = undefined;
    try {
      await save({ windowMinutes, intervalMs: Math.round(seconds * 1000) }, revision);
      draft = undefined;
      saved = config.revision;
    } catch (reason) {
      error = reason;
    } finally {
      saving = false;
    }
  }
</script>

<form class="panel res-settings" onsubmit={submit}>
  <fieldset class="form-shell" disabled={blocked}>
    <label class="field">
      {t('监视窗口', 'Window')}
      <span>
        <input type="number" name="windowMinutes" required min={ranges.windowMinutes.min}
          max={ranges.windowMinutes.max} step={ranges.windowMinutes.step}
          bind:value={() => fields.windowMinutes, value => edit({ ...fields, windowMinutes: value })} />
        {t('分钟', 'min')}
      </span>
    </label>
    <label class="field">
      {t('采样间隔', 'Sampling interval')}
      <span>
        <input type="number" name="intervalSeconds" required min={ranges.intervalMs.min / 1000}
          max={ranges.intervalMs.max / 1000} step={ranges.intervalMs.step / 1000}
          bind:value={() => fields.seconds, value => edit({ ...fields, seconds: value })} />
        {t('秒', 's')}
      </span>
    </label>
    <div class="actions">
      <button type="button" onclick={() => edit(from(config.defaults))}>{t('恢复默认', 'Reset to defaults')}</button>
      <button class="primary" type="submit" disabled={(!draft && !changedOnDisk) || conflict}>
        {saving ? t('正在保存…', 'Saving…') : t('保存并应用', 'Save and apply')}
      </button>
    </div>
  </fieldset>
  <button class="text-action recheck" type="button" disabled={saving || checking} onclick={recheck}>
    {checking ? t('正在检查…', 'Checking…') : t('重新检查配置', 'Recheck settings')}
  </button>
  {#if config.invalid}
    <div class="feedback warning invalid-file" role="status">
      {t('监控配置文件无法读取，已保留原文件和当前生效的设置。请修复或移走磁盘上的 resource-monitor.json，再点击「重新检查配置」。',
        'Saving is disabled. The original file and active settings are preserved. Repair or move resource-monitor.json on disk, then choose Recheck settings.')}
    </div>
  {:else if conflict}
    <div class="feedback warning" role="status">
      {t('已读取更新的配置，你的草稿仍然保留。', 'Newer settings are available. Your draft is preserved.')}
      <button type="button" onclick={() => edit()}>{t('采用新配置', 'Use new settings')}</button>
      <button type="button" onclick={() => edit({ ...fields, revision: config.revision })}>
        {t('继续编辑草稿', 'Keep editing draft')}
      </button>
    </div>
  {:else if error}
    <p class="feedback warning" role="status">{readableError(error, t)}</p>
  {:else if changedOnDisk}
    <p class="feedback warning" role="status">
      {t('磁盘配置与运行设置不同。核对后点击「保存并应用」使更改生效。',
        'The file differs from the active settings. Check the values and choose Save and apply to activate them.')}
    </p>
  {:else if saved === config.revision}
    <p class="saved" role="status">{t('已为此配置的所有管理员应用设置。', 'Settings applied for all administrators using this configuration.')}</p>
  {/if}
</form>

<style>
  .res-settings { padding: 14px var(--res-pad); }
  fieldset, .field, .field span, .actions { display: flex; align-items: center; }
  fieldset { flex-wrap: wrap; gap: 14px 24px; }
  .field { flex-direction: row; gap: 12px; }
  .field span { gap: 7px; font-weight: 400; color: var(--muted); }
  .field input { width: 5rem; padding: 9px; }
  .actions { margin-inline-start: auto; }
  button.primary { padding: 9px 15px; }
  .recheck { margin-top: 8px; padding: 0; }
  .res-settings [role="status"] { margin: 12px 0 0; }
  @media (max-width: 760px) {
    .actions { margin: 0; }
    .field { justify-content: space-between; flex: 1 0 min(100%, 245px); flex-wrap: wrap; gap: 6px; }
  }
</style>
