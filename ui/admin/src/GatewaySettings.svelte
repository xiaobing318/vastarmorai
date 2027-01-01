<script lang="ts">
  import { onMount } from 'svelte';
  import { ApiError, readableError, type api, type GatewaySettings, type GatewaySnapshot, type Localize } from './api';

  let { t, request, onreload, busy = $bindable() }: {
    t: Localize;
    request: typeof api;
    onreload: () => Promise<unknown>;
    busy: boolean;
  } = $props();

  const fields = $derived([
    {
      key: 'maxModelRequestMiB', title: t('单次模型请求大小', 'Request size'), unit: 'MiB',
      hint: t('包括编码后的图片。提高上限可接收更大的正文，也会增加内存占用。',
        'Includes encoded images. A higher limit accepts larger bodies and can use more memory.'),
    },
    {
      key: 'maxConcurrentModelRequests', title: t('最大并发模型请求', 'Concurrent requests'), unit: t('路', 'requests'),
      hint: t('网关同时受理的普通模型请求数。模型槽位忙时，已受理的请求可以排队。网关名额用完后，新请求返回 HTTP 429。',
        'The gateway admits this many ordinary model requests at once. Accepted requests may queue for a model slot. Once the gateway limit is reached, new requests receive HTTP 429.'),
    },
    {
      key: 'modelRequestBodyTimeoutSeconds', title: t('请求正文读取时间', 'Upload timeout'), unit: t('秒', 'seconds'),
      hint: t('网关等待完整正文的最长时间。调大后适合慢速上传，也会延长并发名额的占用。',
        'How long the gateway waits for the full body. Longer timeouts allow slower uploads but hold gateway capacity longer.'),
    },
  ] as const);
  let data = $state.raw<GatewaySnapshot | null>(null);
  let draft = $state<GatewaySettings | null>(null);
  let loading = $state(false);
  let saved = $state(false);
  let failure = $state<unknown>(null);
  const stale = $derived(failure instanceof ApiError && failure.status === 409);
  const changed = $derived(data && draft && (draft.enableCorsProxy !== data.saved.enableCorsProxy
    || fields.some(({ key }) => draft?.[key] !== data?.saved[key])));
  const valid = $derived(fields.every(({ key }) => {
    if (!draft || !data) return false;
    const { minimum, maximum } = data.ranges[key];
    return Number.isInteger(draft[key]) && draft[key] >= minimum && draft[key] <= maximum;
  }));
  const capacity = $derived(valid && draft ? draft.maxModelRequestMiB * draft.maxConcurrentModelRequests : 0);
  function enabled(value: boolean) {
    return value ? t('开启', 'On') : t('关闭', 'Off');
  }

  async function load(signal?: AbortSignal) {
    loading = true;
    saved = false;
    try {
      data = await request<GatewaySnapshot>('/gateway-settings', 'GET', undefined, signal);
      draft = { ...data.saved };
      failure = null;
    } catch (error) {
      if (!signal?.aborted) failure = error;
    } finally {
      loading = false;
    }
  }
  onMount(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  });

  async function submit(event: SubmitEvent) {
    event.preventDefault();
    if (!data || !valid || busy || loading || stale || !changed) return;
    busy = true;
    saved = false;
    failure = null;
    try {
      data = await request<GatewaySnapshot>('/gateway-settings', 'PUT', {
        revision: data.revision, settings: draft,
      });
      draft = { ...data.saved };
      saved = true;
      // MCP settings share the configuration revision with the gateway.
      await onreload();
    } catch (error) {
      failure = error;
    } finally {
      busy = false;
    }
  }
</script>

<header class="page-heading">
  <div>
    <h1>{t('网关与模型容量', 'Gateway & model capacity')}</h1>
    <p>{t('保存后重启整套服务生效。MCP 和会话归档继续使用各自的限额。',
      'Restart the service manager to apply saved settings. MCP and session archiving have separate limits.')}</p>
  </div>
</header>
{#if data && draft}
  <form class="panel gateway" onsubmit={submit} oninput={() => saved = false}>
    <fieldset class="form-shell" disabled={loading || busy || stale}>
      {#each fields as {key, title, unit, hint}}
        {@const {minimum, maximum} = data.ranges[key]}
        <div class="setting">
          <div>
            <label for={key}>{title}</label>
            <p id={key + '-hint'} class="quiet">{hint}</p>
            <p class="values">
              {t('当前生效', 'Effective')} <strong>{data.effective[key]} {unit}</strong>
              · {t('已保存', 'Saved')} <strong>{data.saved[key]} {unit}</strong>
            </p>
          </div>
          <div class="field">
            <div class="entry">
              <input type="number" id={key} name={key} min={minimum} max={maximum} step="1"
                required bind:value={draft[key]} aria-describedby={key + '-hint ' + key + '-range'} />
              {unit}
            </div>
            <small id={key + '-range'} class="quiet">
              {minimum}–{maximum} · {t('默认', 'Default')} {data.defaults[key]}
            </small>
          </div>
        </div>
      {/each}
      <div class="setting">
        <div>
          <label for="enableCorsProxy">{t('外部请求转发', 'External request forwarding')}</label>
          <p class="quiet" id="proxy-hint">{t(
            '仅在自定义远程 MCP 需要浏览器通过 /cors-proxy 转发请求时开启。关闭不影响公网聊天及两个内置 MCP。',
            'Enable only for remote MCP servers that need browser requests forwarded via /cors-proxy. Public chat and both built-in MCP servers work with this off.',
          )}</p>
          <p class="values">
            {t('当前生效', 'Effective')} <strong>{enabled(data.effective.enableCorsProxy)}</strong>
            · {t('已保存', 'Saved')} <strong>{enabled(data.saved.enableCorsProxy)}</strong>
          </p>
        </div>
        <div class="field">
          <select id="enableCorsProxy" name="enableCorsProxy" bind:value={draft.enableCorsProxy} aria-describedby="proxy-hint">
            <option value={false}>{enabled(false)}</option>
            <option value={true}>{enabled(true)}</option>
          </select>
          <small class="quiet">{t('默认', 'Default')} {enabled(data.defaults.enableCorsProxy)}</small>
        </div>
      </div>
    </fieldset>
    <div class="impact" role="status">
      {t('预计同时接收的正文总量上限', 'Combined request body limit')}
      <strong>{!capacity ? '—' : capacity % 1024 ? capacity + ' MiB' : capacity / 1024 + ' GiB'}</strong>
      <p>{t('按单次大小乘以并发数估算。实际内存占用还包括复制和转发开销。',
        'Request size multiplied by concurrency. Copying and forwarding require extra memory.')}</p>
    </div>
    {#if data.restartRequired}
      <p class="feedback warning" role="status">{t('已保存的设置与当前生效值不同，等待重启生效。',
        'Saved settings differ from the running configuration. Restart required.')}</p>
    {:else if saved}
      <p class="feedback success" role="status">{t('设置已保存，与当前生效值一致。', 'Saved. Settings match the running configuration.')}</p>
    {/if}
    {#if failure}<p class="feedback error" role="alert">{readableError(failure, t)}</p>{/if}
    <div class="form-actions">
      <button type="button" disabled={busy || loading} onclick={() => void load()}>
        {changed ? t('放弃修改并重新载入', 'Discard changes and reload') : t('重新载入', 'Reload')}
      </button>
      <button type="button" disabled={busy || loading || stale} onclick={() => {
        if (data) draft = { ...data.defaults };
        saved = false;
      }}>{t('恢复默认', 'Restore defaults')}</button>
      <button class="primary" disabled={busy || loading || !changed || !valid || stale}>
        {busy ? t('正在保存…', 'Saving…') : t('保存设置', 'Save settings')}
      </button>
    </div>
  </form>
{:else if failure}
  <p class="feedback error" role="alert">{readableError(failure, t)}</p>
  <button onclick={() => void load()} disabled={loading}>{t('重试', 'Retry')}</button>
{:else}
  <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
{/if}

<style>
  .gateway { padding: 0 clamp(16px, 3vw, 32px) 24px; }
  .setting {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 13rem;
    align-items: center;
    gap: 20px;
    padding-block: 20px;
    border-bottom: 1px solid var(--line);
  }
  .setting label { font-weight: 640; }
  .setting p { margin-top: 6px; }
  .values { font-size: 13px; color: var(--muted); }
  .entry { display: flex; gap: 10px; align-items: center; }
  .entry input { width: 7rem; }
  .field small { font-size: 13px; font-weight: 450; }
  .impact strong { margin-left: 8px; color: var(--green); }
  @media (max-width: 700px) {
    .setting { grid-template-columns: minmax(0, 1fr); gap: 12px; }
  }
</style>
