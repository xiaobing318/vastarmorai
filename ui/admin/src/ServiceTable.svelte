<script lang="ts">
  import { canEditSettings, canRunAction, live, statusLabel, type Localize, type Service, type ServiceAction, type ServiceList } from './api';
  let {
    services,
    materialsStatus = 'unknown',
    t,
    busy,
    onaction,
    onsettings,
  }: {
    services: Service[];
    materialsStatus: ServiceList['materialsStatus'];
    t: Localize;
    busy: boolean;
    onaction: (id: string, action: ServiceAction) => void;
    onsettings: (id: string) => void;
  } = $props();
  let expanded = $state<string | null>(null);
  const actionText = (action: string | null | undefined) => {
    switch (action) {
      case 'start':
        return t('启动', 'Start');
      case 'stop':
        return t('停止', 'Stop');
      case 'restart':
        return t('重启', 'Restart');
      case 'settings':
        return t('应用设置', 'Apply settings');
      default:
        return action || '—';
    }
  };
</script>

<header class="page-heading">
  <div>
    <h1>{t('服务管理', 'Service management')}</h1>
    <p>{t('查看 MCP 实例的运行状态，管理启动与停止。', 'Monitor and control your MCP instances.')}</p>
  </div>
  <span class="service-count"
    ><span class="led"></span>{services.filter(live).length} / {services.length}
    {t('运行中', 'running')}</span
  >
</header>
<section class="panel service-panel" aria-label={t('MCP 服务实例', 'MCP instances')}>
  <div class="panel-title">
    <h2>{t('MCP 服务实例', 'MCP instances')}</h2>
    <span class="status" role="status" class:running={materialsStatus === 'ok'}
      class:failed={materialsStatus === 'unavailable'} class:degraded={materialsStatus === 'degraded'}>
      <span aria-hidden="true"></span>{t('资料查询', 'Materials lookup')} · {statusLabel(materialsStatus, t)}
    </span>
  </div>
  <div class="table-scroll">
    <table>
      <thead
        ><tr
          ><th>{t('实例名称', 'Instance')}</th><th>{t('实际端口', 'Port')}</th><th
            >{t('运行状态', 'Status')}</th
          ><th>{t('随服务启动', 'Starts on launch')}</th><th>{t('操作', 'Actions')}</th></tr
        ></thead
      >
      <tbody>
        {#each services as service (service.id)}
          {@const isOpen = expanded === service.id}
          <tr class:expanded={isOpen}>
            <th scope="row"
              ><button
                class="instance-toggle"
                aria-expanded={isOpen}
                onclick={() => (expanded = isOpen ? null : service.id)}
              >
                <span aria-hidden="true" class="chevron" class:open={isOpen}></span>{service.id}</button
              ></th
            >
            <td class="mono">{service.port ?? '—'}</td>
            <td
              ><span
                class="status"
                class:running={live(service)}
                class:failed={['failed', 'error'].includes(service.status)}
                ><span></span>{statusLabel(service.status, t)}</span
              ></td
            >
            <td>
              {#if service.configurationStatus === 'removed'}
                {t('已从配置移除', 'Removed from configuration')}
              {:else if service.configurationStatus === 'typeChanged'}
                {t('实例类型已变更', 'Instance type changed')}
                <small class="configuration-note">
                  {service.type} → {service.configuredType ?? '—'} · {t('重启整套服务后生效', 'Takes effect after a full restart')}
                </small>
              {:else}
                {service.enabled ? t('已启用', 'Enabled') : t('已停用', 'Disabled')}
                {#if service.configurationStatus === 'pendingRestart'}
                  <small class="configuration-note">{t('重启整套服务后可用', 'Available after a full restart')}</small>
                {/if}
              {/if}
            </td>
            <td
              ><div class="actions compact">
                <button
                  disabled={busy || !canRunAction(service, 'start')}
                  onclick={() => onaction(service.id, 'start')}>{t('启动', 'Start')}</button
                >
                <button
                  disabled={busy || !canRunAction(service, 'stop')}
                  onclick={() => onaction(service.id, 'stop')}>{t('停止', 'Stop')}</button
                >
                <button
                  disabled={busy || !canRunAction(service, 'restart')}
                  onclick={() => onaction(service.id, 'restart')}>{t('重启', 'Restart')}</button
                >
              </div></td
            >
          </tr>
          {#if isOpen}
            <tr class="details"
              ><td colspan="5"
                ><div class="instance-details">
                  <div>
                    <span>{t('首选端口', 'Preferred port')}</span><strong class="mono"
                      >{service.preferredPort}</strong
                    >
                  </div>
                  <div>
                    <span>{t('最近操作', 'Last action')}</span><strong
                      >{actionText(service.lastAction)}</strong
                    >
                  </div>
                  <button class="text-action" disabled={busy} onclick={() => onsettings(service.id)}>
                    {canEditSettings(service) ? t('实例设置', 'Instance settings') : t('实例详情', 'Instance details')} →
                  </button>
                </div>
                {#if service.error}<p class="feedback error">{service.error}</p>{/if}</td
              ></tr
            >
          {/if}
        {:else}
          <tr
            ><td colspan="5" class="empty"
              >{t('当前配置没有 MCP 实例。', 'No MCP instances in this configuration.')}</td
            ></tr
          >
        {/each}
      </tbody>
    </table>
  </div>
</section>

<style>
  .panel-title { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .status.degraded { color: #875300; }
  .status.degraded span { background: #ba7f10; }
</style>
