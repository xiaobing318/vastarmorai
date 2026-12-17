<script lang="ts">
  import { onMount } from 'svelte';
  import wordmark from '../assets/vastarmorai-wordmark.svg?no-inline';
  import {
    api, ApiError, passwordError, passwordHint, readableError,
    type Localize, type Session, type SetupStatus,
  } from './api';

  let { t, notice, onlogin }: {
    t: Localize;
    notice: string;
    onlogin: (session: Session) => void;
  } = $props();

  let setup = $state<SetupStatus | null>(null);
  let busy = $state(true);
  let renewed = $state(false);
  let complete = $state(false);
  let failure = $state<unknown>(null);
  let code = $state('');
  let password = $state('');
  let confirmation = $state('');
  let invalid = $state(false);
  let expiry = $state(0);
  const validation = $derived(invalid ? passwordError(password, confirmation, t) : '');
  const required = $derived(setup?.setupRequired && !complete);

  // The manager owns expiry. A local timer only prompts the operator to refresh.
  $effect(() => {
    if (!required || !setup?.codePath || setup.expired) return;
    const timer = window.setTimeout(() => {
      if (setup) setup.expired = true;
      code = '';
    }, Math.max(0, expiry - Date.now()));
    return () => window.clearTimeout(timer);
  });

  function showLogin() {
    complete = true;
    code = password = confirmation = '';
    invalid = false;
    failure = null;
  }

  async function loadSetup() {
    busy = true;
    failure = null;
    setup = null;
    code = password = confirmation = '';
    invalid = false;
    renewed = false;
    try {
      let status = await api<SetupStatus>('/setup');
      if (status.setupRequired && status.codePath && status.expired) {
        status = await api<SetupStatus>('/setup/renew', 'POST');
        renewed = status.setupRequired;
      }
      expiry = Date.now() + status.expiresInSeconds * 1000;
      setup = status;
    } catch (e) {
      if (e instanceof ApiError && e.code === 'setup_complete') showLogin();
      else failure = e;
    } finally {
      busy = false;
    }
  }
  onMount(() => { void loadSetup(); });

  async function submit(event: SubmitEvent) {
    event.preventDefault();
    if (busy) return;
    failure = null;
    invalid = Boolean(required && passwordError(password, confirmation, t));
    if (invalid) return;
    busy = true;
    try {
      if (required) {
        await api('/setup', 'POST', { code: code.trim(), password });
        showLogin();
      } else {
        onlogin(await api<Session>('/login', 'POST', { password }));
      }
    } catch (e) {
      if (e instanceof ApiError && e.code === 'setup_complete') showLogin();
      else if (e instanceof ApiError && e.code === 'setup_required') {
        complete = false;
        await loadSetup();
      } else {
        if (e instanceof ApiError && e.code === 'setup_expired' && setup) {
          setup.expired = true;
          code = '';
        }
        failure = e;
      }
    } finally {
      busy = false;
    }
  }
</script>

{#if !setup && !complete}
  {#if failure}
    <p class="feedback error" role="alert">{readableError(failure, t)}</p>
    <button onclick={loadSetup}>{t('重试', 'Retry')}</button>
  {:else}
    <p class="quiet" role="status">{t('正在检查管理密码…', 'Checking administrator access…')}</p>
  {/if}
{:else if required && setup}
  <section class="login-panel panel setup">
    <h1>{t('设置管理密码', 'Set administrator password')}</h1>
    <p class="login-host">{location.host}</p>
    <p class="quiet">{t(
      '首次使用或仍在使用旧版默认密码时，请先设置新密码。此时管理功能已锁定，聊天不受影响。',
      'Set a new password on first use or when upgrading from the previous default password. Management is locked. Chat stays available.',
    )}</p>
    {#if !setup.codePath}
      <p class="feedback error" role="alert">{t(
        '无法安全生成设置码。请检查运行目录权限，修复后重启服务。',
        'Cannot securely create a setup code. Check the run directory permissions and restart the service.',
      )}</p>
      <button class="login-submit" onclick={loadSetup}>{t('重新检查', 'Check again')}</button>
    {:else if setup.expired}
      <p class="feedback warning" role="alert">{t('设置码已过期，请重新获取。', 'Your setup code expired. Request a new code.')}</p>
      <button class="primary login-submit" disabled={busy} onclick={loadSetup}>{t('获取新设置码', 'Get a new setup code')}</button>
    {:else}
      <div class="impact">
        {renewed ? t('设置码已更新。', 'A new code is available. ') : ''}
        {t('请以运行服务的本机账户打开数据根目录下的文件。', 'Use the local service account to open this file under the data directory.')}
        <code>{setup.codePath}</code>
        {t('一次性设置码有效至', 'One-time code valid until')} {new Date(expiry).toLocaleTimeString()}
        · {t('可用 --Status 查看位置', 'Use --Status to locate the file')}
      </div>
      <form id="setup-form" onsubmit={submit}>
        <fieldset class="form-shell" disabled={busy}>
          <label class="field">{t('一次性设置码', 'One-time setup code')}
            <input id="setup-code" type="password" required autocomplete="off" bind:value={code} />
          </label>
          <label class="field">{t('新密码', 'New password')}
            <input id="setup-password" type="password" required autocomplete="new-password" bind:value={password} />
            <span class="quiet">{passwordHint(t)}</span>
          </label>
          <label class="field">{t('确认新密码', 'Confirm new password')}
            <input id="setup-confirmation" type="password" required autocomplete="new-password" bind:value={confirmation} />
          </label>
          {#if failure || validation}
            <p class="feedback error" role="alert">{validation || readableError(failure, t)}</p>
          {/if}
          <button id="setup-submit" class="primary login-submit">
            {busy ? t('正在保存…', 'Saving…') : t('设置密码', 'Set password')}
          </button>
        </fieldset>
      </form>
    {/if}
  </section>
{:else}
  <section class="login-panel panel">
    <img class="login-brand" src={wordmark} alt="" width="52" height="52" />
    <h1>{t('管理员登录', 'Administrator sign-in')}</h1>
    <p class="login-host">{location.host}</p>
    {#if (complete || notice) && !failure}
      <p class="feedback success" role="status">
        {complete ? t('已完成设密，请使用新密码登录。', 'Setup complete. Sign in with the new password.') : notice}
      </p>
    {/if}
    <form onsubmit={submit}>
      <label class="field">{t('管理密码', 'Administrator password')}
        <input type="password" required autocomplete="current-password" bind:value={password} />
      </label>
      {#if failure}<p class="feedback error" role="alert">{readableError(failure, t)}</p>{/if}
      <button class="primary login-submit" disabled={busy}>
        {busy ? t('正在登录…', 'Signing in…') : t('登录', 'Sign in')}
      </button>
    </form>
  </section>
{/if}

<style>
  .setup { width: min(550px, 100%); min-width: 0; }
  .setup h1 { margin-top: 0; }
  .setup .login-host, .feedback.success { margin-bottom: 12px; }
  .setup .field { margin-top: 15px; }
  code { display: block; margin-block: 8px; line-height: 1.4; }
</style>
