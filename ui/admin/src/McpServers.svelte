<script lang="ts">
  import SettingsPane from './SettingsPane.svelte';
  import {
    canEditSettings, canRunAction, live, statusLabel,
    type Localize, type ServiceAction, type ServiceList, type Settings, type SettingsChange,
  } from './api';

  let { list, selectedId, busy, outdated, t, onselect, onaction, onsave, onreload }: {
    list: ServiceList;
    selectedId: string | null;
    busy: boolean;
    outdated: boolean;
    t: Localize;
    onselect: (id: string) => void;
    onaction: (id: string, action: ServiceAction) => void;
    onsave: (id: string, update: SettingsChange) => Promise<void>;
    onreload: () => Promise<ServiceList | null>;
  } = $props();
  const selected = $derived(list.services.find((service) => service.id === selectedId));
  const health = $derived(outdated ? 'unknown' : list.materialsStatus ?? 'unknown');
  const actions = ['start', 'stop', 'restart'] as const;
  let editor = $state<ReturnType<typeof SettingsPane>>();
  let reviews = $state.raw<{ id: string; type: string; settings: Settings | null }[]>([]);

  function actionText(action?: string | null) {
    switch (action) {
      case 'start': return t('启动', 'Start');
      case 'stop': return t('停止', 'Stop');
      case 'restart': return t('重启', 'Restart');
      case 'settings': return t('应用设置', 'Apply settings');
      default: return action || '—';
    }
  }

  // Called before the keyed editor is destroyed. Never retain a key or turn this
  // read-only copy into a draft for a new service with the same identifier.
  export function reconcile(next: ServiceList) {
    if (!selected) return;
    const replacement = next.services.find((service) => service.id === selected.id);
    if (replacement && replacement.type === selected.type && canEditSettings(replacement)) return;
    const settings = editor?.draftForReview() ?? null;
    if (settings || !replacement) {
      // The same ID can disappear and reappear with different drafts between polls.
      const previous = { id: selected.id, type: selected.type, settings };
      reviews = [...reviews.filter((item) => item.settings), previous];
    }
  }
  export function allowLeave() {
    if (reviews.some((item) => item.settings))
      return window.confirm(t('离开此页将丢弃所有未保存的实例草稿，是否继续？', 'Leave this page and discard all unsaved instance drafts?'));
    return allowSwitch();
  }
  function allowSwitch() {
    return !editor?.hasChanges() ||
      window.confirm(t('放弃当前实例未保存的设置并继续？', 'Discard changes to the current instance and continue?'));
  }
  function choose(id: string) {
    if (id === selectedId) return;
    if (busy || !allowSwitch()) {
      const radio = document.getElementById('mcp-instance-' + selectedId) as HTMLInputElement | null;
      if (radio) { radio.checked = true; radio.focus(); }
      return;
    }
    reviews = reviews.filter((item) => item.settings);
    onselect(id);
  }
</script>

<header class="page-heading">
  <h1>MCP Servers</h1>
  <div class="summary" role="status" class:outdated
    title={list.snapshotAt ? t('服务快照', 'Service snapshot') + ' · ' + new Date(list.snapshotAt * 1000).toLocaleString() : undefined}>
    <span>{list.services.filter(live).length} / {list.services.length} {t('运行中', 'running')}</span>
    <span class="status" class:running={health === 'ok'}
      class:failed={health === 'unavailable'} class:degraded={health === 'degraded'}>
      <span aria-hidden="true"></span>{t('资料查询', 'Materials lookup')} · {statusLabel(health, t)}
    </span>
  </div>
</header>
{#each reviews as previous (previous)}
  <div class="feedback warning" role="status">
    <strong>{previous.id} · {previous.type}</strong>
    {t('原实例已移除或变更，旧配置无法写入。', 'The original instance was removed or changed. Its old settings cannot be applied.')}
    {#if previous.settings}
      <details>
        <summary>{t('核对未保存的设置（不含密钥）', 'Review unsaved settings (excluding keys)')}</summary>
        <dl class="effective">
          {#each Object.entries(previous.settings) as [name, value]}
            <dt>{name}</dt><dd>{Array.isArray(value) ? value.join(' → ') : String(value)}</dd>
          {/each}
        </dl>
      </details>
    {/if}
    <button class="text-action" onclick={() => reviews = reviews.filter((item) => item !== previous)}>
      {previous.settings ? t('丢弃草稿', 'Discard draft') : t('关闭', 'Dismiss')}
    </button>
  </div>
{/each}
{#if selected}
  <div class="mcp-layout">
    <div class="panel mcp-list" role="radiogroup" aria-labelledby="mcp-list-title">
      <h2 id="mcp-list-title">{t('服务实例', 'Service instances')}</h2>
      {#each list.services as service (service.id)}
        <label class="mcp-option" class:selected={service.id === selectedId}>
          <input type="radio" name="mcp-instance" id={'mcp-instance-' + service.id}
            checked={service.id === selectedId} disabled={busy} onchange={() => choose(service.id)} />
          <span class="mcp-option-text">
            <strong>{service.id}</strong>
            <span class="option-details">
              <span class:failed={['failed', 'error'].includes(service.status)}>
                {statusLabel(service.status, t)} · {service.port ?? '—'}
              </span>
              <span>{t('自动恢复尝试', 'Recovery attempts')} {service.restarts}</span>
            </span>
          </span>
        </label>
      {/each}
    </div>
    <section class="panel mcp-detail" aria-labelledby="mcp-detail-title">
      <div class="control-row">
        <h2 id="mcp-detail-title">{selected.id}</h2>
        <div class="actions">
          {#each actions as kind}
            <button disabled={busy || outdated || !canRunAction(selected, kind)}
              onclick={() => onaction(selected.id, kind)}>{actionText(kind)}</button>
          {/each}
        </div>
      </div>
      <dl class="running-info">
        <div><dt>{t('首选端口', 'Preferred port')}</dt><dd>{selected.preferredPort}</dd></div>
        <div><dt>{t('随服务启动', 'Starts on launch')}</dt>
          <dd>{selected.configurationStatus === 'removed' ? '—'
            : selected.enabled ? t('已启用', 'Enabled') : t('已停用', 'Disabled')}</dd>
        </div>
        <div><dt>{t('最近操作', 'Last action')}</dt><dd>{actionText(selected.lastAction)}</dd></div>
      </dl>
      {#if selected.error}<p class="feedback error">{selected.error}</p>{/if}
      {#if canEditSettings(selected)}
        <h3>{t('实例设置', 'Instance settings')}</h3>
        {#key selected.id + ':' + selected.type}
          <SettingsPane bind:this={editor} service={selected} {list} {t} {busy} {outdated} {onsave} {onreload} />
        {/key}
      {:else}
        <p class="quiet">
          {#if selected.configurationStatus === 'removed'}
            {t('该实例已从配置中移除。', 'This instance has been removed from the configuration.')}
          {:else if selected.configurationStatus === 'pendingRestart'}
            {t('重启整套服务后即可编辑该实例。', 'Restart the service manager to edit this instance.')}
          {:else if selected.configurationStatus === 'typeChanged'}
            {t('实例类型已变更，重启整套服务后生效。', 'The instance type has changed. Restart the service manager to apply it.')}
            {selected.type} → {selected.configuredType ?? '—'}
          {:else}
            {t('此实例类型没有可编辑的设置。', 'This instance type has no editable settings.')}
          {/if}
        </p>
      {/if}
    </section>
  </div>
{:else}
  <p class="panel empty">{t('当前没有 MCP 实例。', 'No MCP instances are available.')}</p>
{/if}

<style>
  .page-heading, .summary, .option-details, .control-row, .running-info, .running-info div {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
  }
  .summary { gap: 8px 20px; color: var(--green); font-weight: 650; }
  .summary.outdated { color: var(--muted); }
  .summary .status { font-size: inherit; }
  .failed { color: #a23532; }
  .degraded { color: #875300; }
  .degraded span { background: #ba7f10; }
  .mcp-layout {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.86fr);
    gap: clamp(16px, 1.6vw, 24px);
  }
  .mcp-list { padding: 21px 12px; }
  .mcp-list h2 { margin: 0 10px 18px; font-size: 21px; }
  .mcp-option {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 14px 12px;
    border-radius: 8px;
    cursor: pointer;
  }
  .mcp-option:hover, .mcp-option.selected { background: var(--wash); }
  .mcp-option input { flex: none; width: 20px; height: 20px; margin: 0; }
  .mcp-option-text { display: grid; gap: 6px; overflow-wrap: anywhere; }
  .mcp-option-text strong { font-size: 17px; line-height: 1.35; }
  .option-details { gap: 4px 18px; color: var(--muted); font-size: 14px; font-variant-numeric: tabular-nums; }
  .mcp-detail { min-width: 0; padding: clamp(16px, 2vw, 24px); overflow-wrap: anywhere; }
  .control-row { justify-content: space-between; gap: 12px; }
  .control-row h2 { font-size: clamp(20px, 1.85vw, 26px); }
  .actions button { font-size: 15px; padding: 8px 18px; }
  .actions button:disabled { background: #e8eeea; opacity: .65; }
  .running-info {
    gap: 8px 24px;
    margin: 12px 0 20px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--line);
    font-size: 15px;
  }
  .running-info dt { color: var(--muted); }
  .running-info dd { margin-left: 7px; }
  .feedback { margin: 0 0 16px; }
  h3 { font-size: 19px; margin-bottom: 17px; }
  @media (max-width: 800px) {
    .mcp-layout { grid-template-columns: minmax(0, 1fr); }
    .mcp-list { padding: 14px 8px 8px; }
    .mcp-list h2 { font-size: 18px; margin-bottom: 8px; }
    .mcp-option { padding: 10px; }
    .mcp-option-text strong { font-size: 16px; }
  }
</style>
