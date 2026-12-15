<script lang="ts">
  import SettingsPane from './SettingsPane.svelte';
  import { canEditSettings, live, statusLabel, type Localize, type ServiceList, type SettingsChange } from './api';

  let { list, selectedId, busy, t, onselect, onsave, onreload }: {
    list: ServiceList;
    selectedId: string | null;
    busy: boolean;
    t: Localize;
    onselect: (id: string) => void;
    onsave: (id: string, update: SettingsChange) => Promise<void>;
    onreload: () => Promise<ServiceList | null>;
  } = $props();
  const selected = $derived(list.services.find((service) => service.id === selectedId));
</script>

<header class="page-heading"><h1>MCP Servers</h1></header>
{#if selected}
  <div class="mcp-layout">
    <div class="panel mcp-list" role="radiogroup" aria-label={t('MCP 服务实例', 'MCP instances')}>
      {#each list.services as service (service.id)}
        <label class="mcp-option" class:selected={service.id === selectedId}>
          <span class="mcp-option-text">
            <strong>{service.id}</strong>
            <span class="status" class:running={live(service)} class:failed={['failed', 'error'].includes(service.status)}>
              <span aria-hidden="true"></span>{statusLabel(service.status, t)} · {service.port ?? '—'}
            </span>
          </span>
          <input type="radio" name="mcp-instance" id={'mcp-instance-' + service.id}
            checked={service.id === selectedId} disabled={busy} onchange={() => onselect(service.id)} />
        </label>
      {/each}
    </div>
    <section class="panel mcp-detail" aria-labelledby="mcp-detail-title">
      <h2 id="mcp-detail-title">{selected.id}</h2>
      {#if canEditSettings(selected)}
        {#key selected.id + ':' + selected.type}
          <SettingsPane service={selected} {list} {t} {onsave} {onreload} />
        {/key}
      {:else}
        <p class="quiet">
          {#if selected.configurationStatus === 'removed'}
            {t('该实例已从配置中移除。', 'This instance has been removed from the configuration.')}
          {:else if selected.configurationStatus === 'pendingRestart'}
            {t('重启整套服务后即可编辑该实例。', 'Restart the service manager to edit this instance.')}
          {:else if selected.configurationStatus === 'typeChanged'}
            {t('实例类型已变更，重启整套服务后生效。', 'The instance type has changed. Restart the service manager to apply it.')}
          {:else}
            {t('此实例类型没有可编辑的设置。', 'This instance type has no editable settings.')}
          {/if}
        </p>
        <dl class="effective">
          <dt>{t('运行状态', 'Status')}</dt><dd>{statusLabel(selected.status, t)}</dd>
          <dt>{t('实际端口', 'Port')}</dt><dd>{selected.port ?? '—'}</dd>
        </dl>
      {/if}
    </section>
  </div>
{:else}
  <p class="panel empty">{t('当前没有 MCP 实例。', 'No MCP instances are available.')}</p>
{/if}

<style>
  .mcp-layout {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.93fr);
    gap: clamp(16px, 2vw, 28px);
  }
  .mcp-list { padding-block: 8px; }
  .mcp-option {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 18px 20px;
    border-bottom: 1px solid var(--line);
    cursor: pointer;
  }
  .mcp-option:hover, .mcp-option.selected { background: var(--wash); }
  .mcp-option:focus-within { outline: 2px solid var(--green); outline-offset: -2px; }
  .mcp-option-text {
    display: grid;
    gap: 5px;
    overflow-wrap: anywhere;
  }
  .mcp-option-text strong { font-size: 18px; line-height: 1.35; }
  .mcp-option-text .status { font-size: 14px; }
  .mcp-option input { flex: none; }
  .mcp-option:not(.selected):not(:focus-within):not(:hover) input { opacity: 0; }
  .mcp-detail { min-width: 0; padding: clamp(16px, 2vw, 24px); }
  .mcp-detail h2 { font-size: 22px; overflow-wrap: anywhere; margin-bottom: 12px; }
  @media (max-width: 760px) {
    .mcp-layout { grid-template-columns: minmax(0, 1fr); }
    .mcp-option { padding: 12px 16px; }
  }
</style>
