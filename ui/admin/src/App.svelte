<script lang="ts">
  import { onMount, tick } from 'svelte';
  import monogram from '../assets/vastarmorai-monogram.svg?no-inline';
  import SignIn from './SignIn.svelte';
  import GatewaySettings from './GatewaySettings.svelte';
  import McpServers from './McpServers.svelte';
  import Materials from './Materials.svelte';
  import Resources from './Resources.svelte';
  import Usage from './Usage.svelte';
  import SessionData from './SessionData.svelte';
  import Logs from './Logs.svelte';
  import type { UsageReport } from './usage';
  import {
    api,
    ApiError,
    canEditSettings,
    canRunAction,
    passwordError,
    passwordHint,
    readableError,
    setCsrf,
    stableService,
    type Language,
    type ServiceList,
    type ServiceAction,
    type Session,
    type SettingsChange,
  } from './api';

  let language = $state<Language>('zh');
  const t = $derived((zh: string, en: string) => (language === 'zh' ? zh : en));
  let authenticated = $state(false),
    checking = $state(true),
    busy = $state(false);
  let list = $state<ServiceList | null>(null),
    usage = $state<UsageReport | null>(null);
  let year = $state<number | null>(null),
    loadingUsage = $state(false);
  let page = $state('mcp');
  let workspace = $state<ReturnType<typeof McpServers>>();
  let selectedId = $state<string | null>(null);
  let current = $state(''),
    next = $state(''),
    confirmation = $state('');
  let modal = $state<HTMLDialogElement>(),
    menu = $state<HTMLDetailsElement>();
  let notice = $state(''),
    error = $state(''),
    accountError = $state('');
  let serviceReadError = $state<unknown>(null), usageReadError = $state<unknown>(null);
  const readError = $derived(page === 'usage' ? usageReadError :
    page === 'mcp' ? serviceReadError : null);
  const pollMs = 5000;
  let servicesRequest = $state.raw<AbortController | null>(null);
  let serviceExpiry = $state(0);
  let expiryTimer: number | undefined;
  const servicesOutdated = $derived(!serviceExpiry || !!serviceReadError);
  let usageRequest = 0,
    authVersion = 0;
  const pages = $derived([
    { id: 'mcp', label: 'MCP Servers' },
    { id: 'resources', label: t('资源监控', 'Resources') },
    { id: 'usage', label: t('用量统计', 'Usage') },
    { id: 'materials', label: t('资料库', 'Materials') },
    { id: 'sessions', label: t('会话数据', 'Session Data') },
    { id: 'logs', label: t('日志', 'Logs') },
    { id: 'gateway', label: t('网关与模型容量', 'Gateway & model capacity') },
  ]);
  const panelIndex = $derived(pages.findIndex((p) => p.id === page));
  function chooseLanguage(value: Language) {
    language = value;
    try {
      localStorage.setItem('vastarmorai.admin.language', value);
    } catch {
      /* Storage may be disabled. */
    }
    error = '';
    notice = '';
    accountError = '';
  }
  $effect(() => {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en';
    document.title = t('管理后台', 'Administration') + ' · vastarmorai';
  });
  function signedOut() {
    authVersion++;
    cancelServices();
    expireServices();
    usageRequest++;
    setCsrf();
    authenticated = false;
    serviceReadError = null;
    usageReadError = null;
    list = null;
    usage = null;
    page = 'mcp';
    selectedId = null;
    year = null;
    current = '';
    next = '';
    confirmation = '';
    notice = '';
    error = '';
    accountError = '';
    modal?.close();
    loadingUsage = false;
  }
  async function protectedApi<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal) {
    const version = authVersion;
    try {
      return await api<T>(path, method, body, signal);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401 && version === authVersion && !signal?.aborted) signedOut();
      throw e;
    }
  }
  function cancelServices() {
    servicesRequest?.abort();
    servicesRequest = null;
  }
  function expireServices() {
    window.clearTimeout(expiryTimer);
    serviceExpiry = 0;
  }
  function canWriteServices() {
    // A suspended tab can deliver an input event before its overdue timers.
    return !busy && page === 'mcp' && !document.hidden && !servicesOutdated && Date.now() < serviceExpiry;
  }
  async function fetchServices() {
    cancelServices();
    const request = new AbortController();
    const startedAt = Date.now();
    servicesRequest = request;
    try {
      const data = await protectedApi<ServiceList>('/services', 'GET', undefined, request.signal);
      if (request !== servicesRequest) return null;
      if (!Array.isArray(data?.services)) throw new ApiError(503, 'settings_unavailable', '');
      // Normal polls do not block edits. After two missed intervals the old
      // snapshot can still be read, but it no longer authorizes a write.
      const now = Date.now();
      const observed = data.services.length ? data.snapshotAt * 1000 : startedAt;
      const expiry = Math.min(startedAt, observed) + 2 * pollMs;
      if (!Number.isFinite(expiry) || expiry <= now) throw new ApiError(408, 'read_timeout', '');
      workspace?.reconcile(data);
      list = data;
      serviceReadError = null;
      expireServices();
      if (page === 'mcp' && !document.hidden) {
        serviceExpiry = expiry;
        expiryTimer = window.setTimeout(expireServices, expiry - now);
      }
      if (!data.services.some((s) => s.id === selectedId))
        selectedId = data.services[0]?.id ?? null;
      return data;
    } catch (e) {
      if (request === servicesRequest) serviceReadError = e;
      return null;
    } finally {
      if (request === servicesRequest) servicesRequest = null;
    }
  }
  async function reloadServices() {
    if (busy) return null;
    busy = true;
    try {
      return await fetchServices();
    } finally {
      busy = false;
    }
  }
  async function fetchUsage() {
    const request = ++usageRequest;
    loadingUsage = true;
    try {
      const report = await protectedApi<UsageReport>(
        '/analytics' + (year !== null ? '?year=' + year : ''),
      );
      if (request === usageRequest) {
        usageReadError = null;
        usage = report;
        year = report.year;
      }
    } catch (e) {
      if (request === usageRequest) usageReadError = e;
    } finally {
      if (request === usageRequest) loadingUsage = false;
    }
  }
  async function choosePage(id: string) {
    if (busy || id === page || (page === 'mcp' && workspace && !workspace.allowLeave())) return;
    if (page === 'mcp') {
      cancelServices();
      expireServices();
    }
    page = id;
    notice = '';
    error = '';
    if (id === 'usage') await fetchUsage();
    if (id === 'mcp') await fetchServices();
  }
  function tabKey(e: KeyboardEvent, index: number) {
    let i = index;
    if (e.key === 'ArrowRight') i = (index + 1) % pages.length;
    else if (e.key === 'ArrowLeft') i = (index + pages.length - 1) % pages.length;
    else if (e.key === 'Home') i = 0;
    else if (e.key === 'End') i = pages.length - 1;
    else return;
    e.preventDefault();
    void choosePage(pages[i].id);
    if (page === pages[i].id) document.getElementById('tab-' + i)?.focus();
  }
  async function session() {
    checking = true;
    error = '';
    try {
      const s = await api<Session>('/session');
      setCsrf(s.csrfToken);
      authenticated = s.authenticated;
      if (authenticated) await fetchServices();
    } catch (e) {
      error = readableError(e, t);
    } finally {
      checking = false;
    }
  }
  onMount(() => {
    try {
      language = localStorage.getItem('vastarmorai.admin.language') === 'en' ? 'en' : 'zh';
    } catch {
      /* Default to Chinese. */
    }
    void session();
    function visibility() {
      if (!authenticated || page !== 'mcp') return;
      expireServices();
      if (document.hidden) cancelServices();
      else void fetchServices();
    }
    document.addEventListener('visibilitychange', visibility);
    const timer = window.setInterval(() => {
      if (!authenticated || busy || document.hidden) return;
      if (page === 'usage') {
        if (!loadingUsage) void fetchUsage();
      } else if (page === 'mcp' && !servicesRequest) void fetchServices();
    }, pollMs);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', visibility);
      cancelServices();
      expireServices();
    };
  });
  function login(s: Session) {
    setCsrf(s.csrfToken);
    authenticated = s.authenticated;
    notice = '';
    if (authenticated) void fetchServices();
  }
  async function logout() {
    busy = true;
    try {
      await protectedApi('/logout', 'POST');
      signedOut();
    } catch (e) {
      error = readableError(e, t);
    } finally {
      busy = false;
    }
  }
  async function action(id: string, kind: ServiceAction) {
    const service = list?.services.find((s) => s.id === id);
    if (!canWriteServices() || id !== selectedId || !service || !canRunAction(service, kind)) return;
    cancelServices();
    const sessionId = authVersion;
    busy = true;
    error = '';
    notice = '';
    try {
      await protectedApi('/services/' + encodeURIComponent(id) + '/' + kind, 'POST');
      notice =
        id +
        ' · ' +
        {
          start: t('已启动', 'Started'),
          stop: t('已停止', 'Stopped'),
          restart: t('已重启', 'Restarted'),
        }[kind];
    } catch (e) {
      error = readableError(e, t);
    } finally {
      if (sessionId === authVersion) await fetchServices();
      busy = false;
    }
  }
  async function save(id: string, payload: SettingsChange) {
    const service = list?.services.find((s) => s.id === id);
    if (!canWriteServices() || id !== selectedId || !service || !canEditSettings(service) || !stableService(service))
      throw new ApiError(503, 'settings_unavailable', '');
    if (payload.revision !== list?.revision) throw new ApiError(409, 'stale_revision', '');
    cancelServices();
    busy = true;
    error = '';
    notice = '';
    try {
      await protectedApi('/services/' + encodeURIComponent(id) + '/settings', 'PUT', payload);
    } catch (e) {
      if (authenticated) await fetchServices();
      throw e;
    } finally {
      busy = false;
    }
  }
  async function openPassword() {
    if (menu) menu.open = false;
    accountError = '';
    current = '';
    next = '';
    confirmation = '';
    await tick();
    modal?.showModal();
  }
  async function updatePassword(e: SubmitEvent) {
    e.preventDefault();
    accountError = passwordError(next, confirmation, t);
    if (accountError) return;
    busy = true;
    try {
      await api('/password', 'POST', { currentPassword: current, newPassword: next });
      signedOut();
      notice = t('密码已保存，请使用新密码登录。', 'Password saved. Sign in with the new password.');
    } catch (e) {
      accountError = readableError(e, t);
    } finally {
      busy = false;
    }
  }
</script>

<header class="masthead">
  <div class="masthead-inner">
    <div class="brand"><img src={monogram} alt="" width="36" height="36" /><span>vastarmorai</span></div>
    <div class="header-tools">
      <div class="language-switch" role="group" aria-label={t('界面语言', 'Interface language')}>
        <button lang="zh-CN" aria-pressed={language === 'zh'} onclick={() => chooseLanguage('zh')}
          >中文</button
        >
        <span aria-hidden="true">/</span><button
          lang="en"
          aria-pressed={language === 'en'}
          onclick={() => chooseLanguage('en')}>EN</button
        >
      </div>
      {#if authenticated}
        <details class="account-menu" bind:this={menu}>
          <summary>{t('账户', 'Account')} <span class="chevron open"></span></summary>
          <div class="menu-surface">
            <button disabled={busy} onclick={openPassword}>{t('更改密码', 'Change password')}</button>
            <button disabled={busy} onclick={logout}>{t('退出登录', 'Sign out')}</button>
          </div>
        </details>
      {/if}
    </div>
  </div>
</header>
{#if checking}
  <main class="center-state" aria-live="polite">
    {t('正在连接管理服务…', 'Connecting to the manager…')}
  </main>
{:else if !authenticated}
  <main class="login-wrap">
    {#if error}
      <p class="feedback error" role="alert">{error}</p>
      <button onclick={session}>{t('重试', 'Retry')}</button>
    {:else}
      <SignIn {t} {notice} onlogin={login} />
    {/if}
  </main>
{:else}
  <nav class="nav-frame" aria-label={t('管理模块', 'Management areas')}>
    <div class="tabs" aria-label={t('管理模块', 'Management areas')} role="tablist">
      {#each pages as p, i (p.id)}
        <button
          id={'tab-' + i}
          data-page={p.id}
          role="tab"
          aria-selected={p.id === page}
          aria-controls="active-panel"
          tabindex={p.id === page ? 0 : -1}
          disabled={busy}
          onkeydown={(e) => tabKey(e, i)}
          onclick={() => choosePage(p.id)}>{p.label}</button
        >
      {/each}
    </div>
  </nav>
  <main>
    <div class="workspace" class:mcp-workspace={page === 'mcp'} id="active-panel" role="tabpanel" aria-labelledby={'tab-' + panelIndex}>
      {#if readError}
        <div class="feedback warning" role="status">
          {readableError(readError, t)}
          {#if page === 'mcp'}
            {#if list}{t('当前显示上次读取的状态，已暂停操作。', 'Showing outdated information. Actions are paused.')}{/if}
            <button class="text-action" disabled={busy || !!servicesRequest} onclick={reloadServices}>{t('重试', 'Retry')}</button>
          {/if}
        </div>
      {/if}
      {#if page === 'mcp' && list && servicesOutdated && !serviceReadError}
        <div class="feedback warning" role="status">
          {t('正在更新实例状态，暂时无法执行操作或保存设置。', 'Refreshing instances. Actions and saving are paused.')}
        </div>
      {/if}
      {#if error}<div class="feedback error" role="alert">{error}</div>{/if}
      {#if notice}<div class="feedback success" role="status">{notice}</div>{/if}
      {#if page === 'mcp' && list}
        <McpServers bind:this={workspace} {list} {selectedId} {busy} {t} outdated={servicesOutdated}
          onselect={(id) => { selectedId = id; notice = ''; error = ''; }}
          onaction={action} onsave={save} onreload={reloadServices} />
      {:else if page === 'resources'}
        <Resources {t} request={protectedApi} />
      {:else if page === 'usage' && usage}
        <Usage
          data={usage}
          {language}
          loading={loadingUsage}
          onyear={(y) => {
            year = y;
            void fetchUsage();
          }}
        />
      {:else if page === 'materials'}
        <Materials {t} request={protectedApi} onreload={fetchServices} />
      {:else if page === 'sessions'}
        <SessionData {t} {language} request={protectedApi} />
      {:else if page === 'logs'}
        <Logs {t} request={protectedApi} />
      {:else if page === 'gateway'}
        <GatewaySettings {t} request={protectedApi} onreload={fetchServices} bind:busy />
      {:else if !error && !readError}<p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>{/if}
    </div>
  </main>
  <dialog
    class="account-dialog"
    aria-labelledby="password-title"
    bind:this={modal}
    onclose={() => {
      current = '';
      next = '';
      confirmation = '';
      accountError = '';
    }}
  >
    <form onsubmit={updatePassword}>
      <h2 id="password-title">{t('更改管理密码', 'Change administrator password')}</h2>
      <label class="field"
        >{t('当前密码', 'Current password')}<input
          required
          type="password"
          bind:value={current}
          autocomplete="current-password"
        /></label
      >
      <label class="field"
        >{t('新密码', 'New password')}<input
          required
          type="password"
          bind:value={next}
          autocomplete="new-password"
        /><span class="quiet">{passwordHint(t)}</span></label
      >
      <label class="field"
        >{t('确认新密码', 'Confirm new password')}<input
          required
          type="password"
          bind:value={confirmation}
          autocomplete="new-password"
        /></label
      >
      {#if accountError}<p class="feedback error" role="alert">{accountError}</p>{/if}
      <div class="actions">
        <button type="button" disabled={busy} onclick={() => modal?.close()}
          >{t('取消', 'Cancel')}</button
        >
        <button class="primary" disabled={busy}>{t('保存新密码', 'Save new password')}</button>
      </div>
    </form>
  </dialog>
{/if}
