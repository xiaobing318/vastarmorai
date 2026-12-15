<script lang="ts">
  import { onMount, tick } from 'svelte';
  import monogram from '../assets/vastarmorai-monogram.svg?no-inline';
  import wordmark from '../assets/vastarmorai-wordmark.svg?no-inline';
  import ServiceTable from './ServiceTable.svelte';
  import McpServers from './McpServers.svelte';
  import Usage from './Usage.svelte';
  import SessionData from './SessionData.svelte';
  import Logs from './Logs.svelte';
  import type { UsageReport } from './usage';
  import {
    api,
    ApiError,
    readableError,
    setCsrf,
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
  let page = $state('services');
  let selectedId = $state<string | null>(null);
  let password = $state(''),
    current = $state(''),
    next = $state(''),
    confirmation = $state('');
  let modal = $state<HTMLDialogElement>(),
    menu = $state<HTMLDetailsElement>();
  let notice = $state(''),
    error = $state(''),
    accountError = $state('');
  let serviceReadError = $state<unknown>(null), usageReadError = $state<unknown>(null);
  const readError = $derived(page === 'usage' ? usageReadError :
    page === 'services' || page === 'mcp' ? serviceReadError : null);
  let servicesRequest = 0,
    usageRequest = 0,
    authVersion = 0;
  let loadingServices = false;
  const pages = $derived([
    { id: 'services', label: t('服务管理', 'Services') },
    { id: 'usage', label: t('用量统计', 'Usage') },
    { id: 'mcp', label: 'MCP Servers' },
    { id: 'sessions', label: t('会话数据', 'Session Data') },
    { id: 'logs', label: t('日志', 'Logs') },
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
    servicesRequest++;
    usageRequest++;
    setCsrf();
    authenticated = false;
    serviceReadError = null;
    usageReadError = null;
    list = null;
    usage = null;
    page = 'services';
    selectedId = null;
    year = null;
    password = '';
    current = '';
    next = '';
    confirmation = '';
    notice = '';
    error = '';
    accountError = '';
    modal?.close();
    loadingServices = false;
    loadingUsage = false;
  }
  async function protectedApi<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal) {
    const version = authVersion;
    try {
      return await api<T>(path, method, body, signal);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401 && version === authVersion) signedOut();
      throw e;
    }
  }
  async function fetchServices() {
    const request = ++servicesRequest;
    loadingServices = true;
    try {
      const data = await protectedApi<ServiceList>('/services');
      if (request !== servicesRequest) return null;
      list = data;
      serviceReadError = null;
      if (!data.services.some((s) => s.id === selectedId))
        selectedId = data.services[0]?.id ?? null;
      return data;
    } catch (e) {
      if (request === servicesRequest) serviceReadError = e;
      return null;
    } finally {
      if (request === servicesRequest) loadingServices = false;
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
    if (busy || id === page) return;
    page = id;
    notice = '';
    error = '';
    if (id === 'usage') await fetchUsage();
  }
  async function openSettings(id: string) {
    if (busy) return;
    selectedId = id;
    await choosePage('mcp');
    await tick();
    document.getElementById('mcp-instance-' + id)?.focus();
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
    document.getElementById('tab-' + i)?.focus();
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
    const timer = window.setInterval(() => {
      if (!authenticated || busy || document.hidden) return;
      if (page === 'usage') {
        if (!loadingUsage) void fetchUsage();
      } else if ((page === 'services' || page === 'mcp') && !loadingServices) void fetchServices();
    }, 5000);
    return () => window.clearInterval(timer);
  });
  async function login(e: SubmitEvent) {
    e.preventDefault();
    busy = true;
    error = '';
    try {
      const s = await api<Session>('/login', 'POST', { password });
      setCsrf(s.csrfToken);
      authenticated = s.authenticated;
      password = '';
      if (authenticated) {
        notice = '';
        await fetchServices();
      }
    } catch (e) {
      error = readableError(e, t);
    } finally {
      busy = false;
    }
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
    if (busy) return;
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
    accountError = '';
    if (next !== confirmation) {
      accountError = t('两次输入的新密码不一致。', 'The new passwords do not match.');
      return;
    }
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
    <section class="login-panel panel">
      <img class="login-brand" src={wordmark} alt="" width="52" height="52" />
      <h1>{t('管理员登录', 'Administrator sign-in')}</h1>
      <p class="login-host">{location.host}</p>
      {#if notice}<p class="feedback success" role="status">{notice}</p>{/if}
      <form onsubmit={login}>
        <label class="field"
          >{t('管理密码', 'Administrator password')}
          <input type="password" required autocomplete="current-password" bind:value={password} /></label
        >
        {#if error}<p class="feedback error" role="alert">{error}</p>{/if}
        <button class="primary login-submit" disabled={busy}
          >{busy ? t('正在登录…', 'Signing in…') : t('登录', 'Sign in')}</button
        >
      </form>
    </section>
  </main>
{:else}
  <nav class="nav-frame" aria-label={t('管理模块', 'Management areas')}>
    <div class="tabs" aria-label={t('管理模块', 'Management areas')} role="tablist">
      {#each pages as p, i (p.id)}
        <button
          id={'tab-' + i}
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
      {#if readError}<div class="feedback warning" role="status">{readableError(readError, t)}</div>{/if}
      {#if error}<div class="feedback error" role="alert">{error}</div>{/if}
      {#if notice}<div class="feedback success" role="status">{notice}</div>{/if}
      {#if page === 'services' && list}
        <ServiceTable
          services={list.services}
          {t}
          {busy}
          onaction={action}
          onsettings={openSettings}
        />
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
      {:else if page === 'mcp' && list}
        <McpServers {list} {selectedId} {busy} {t} onselect={(id) => (selectedId = id)}
          onsave={save} onreload={fetchServices} />
      {:else if page === 'sessions'}
        <SessionData {t} {language} request={protectedApi} />
      {:else if page === 'logs'}
        <Logs {t} request={protectedApi} />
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
        /></label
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
