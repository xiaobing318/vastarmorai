<script lang="ts">
  import { untrack } from 'svelte';
  import AutoEngineOrder from './AutoEngineOrder.svelte';
  import {
    copySettings,
    live,
    providers,
    readableError,
    sameSettings,
    type Localize,
    type Service,
    type ServiceList,
    type Settings,
    type SettingsChange,
  } from './api';
  let {
    service,
    list,
    t,
    onsave,
    onreload,
  }: {
    service: Service;
    list: ServiceList;
    t: Localize;
    onsave: (id: string, update: SettingsChange) => Promise<void>;
    onreload: () => Promise<ServiceList | null>;
  } = $props();
  const initial = untrack(() => service.settings);
  let draft = $state<Settings>(copySettings(initial));
  let base = $state<Settings>(copySettings(initial));
  let revision = $state(untrack(() => list.revision));
  let key = $state('');
  let saving = $state(false);
  let error = $state('');
  let saved = $state(false);
  let awaitingSnapshot = $state.raw<ServiceList | null>(null);
  let stale = $derived(revision !== list.revision);
  let provider = $derived(String(draft.provider ?? 'auto'));
  let fallbackToFree = $derived(draft.fallbackToFree ?? true);
  let shared = $derived(
    list.services.filter(
      (s) =>
        live(s) &&
        (s.id === service.id ||
          (key.length > 0 &&
            s.type === 'websearch' &&
            (s.effectiveSettings ?? s.settings).provider === provider)),
    ),
  );
  let changed = $derived(!sameSettings(draft, base) || key.length > 0);
  let unapplied = $derived(
    live(service) &&
      (service.effectiveSettings === null || !sameSettings(service.settings, service.effectiveSettings)),
  );
  const fields = [
    ['defaultLimit', '默认结果数', 'Default result count', 1, 100],
    ['maxLimit', '最大结果数', 'Maximum result count', 1, 100],
    ['perResultCharacterLimit', '单条字符上限', 'Characters per result', 256, 100000],
    ['totalCharacterLimit', '总字符上限', 'Total characters', 1024, 1000000],
  ] as const;
  function reset(fresh: ServiceList) {
    const current = fresh.services.find((s) => s.id === service.id);
    if (current) {
      draft = copySettings(current.settings);
      base = copySettings(current.settings);
      revision = fresh.revision;
    }
    key = '';
  }
  $effect(() => {
    if (awaitingSnapshot && list !== awaitingSnapshot) {
      reset(list);
      awaitingSnapshot = null;
    }
  });
  async function reload() {
    saving = true;
    error = '';
    saved = false;
    try {
      const fresh = await onreload();
      if (fresh) reset(fresh);
    } catch (e) {
      error = readableError(e, t);
    } finally {
      saving = false;
    }
  }
  async function submit(event: SubmitEvent) {
    event.preventDefault();
    if (saving || stale) return;
    error = '';
    saved = false;
    const settings = { ...draft };
    if (service.type === 'materials' && Number(settings.defaultLimit) > Number(settings.maxLimit)) {
      error = t('默认结果数不能超过最大结果数。', 'Default result count must not exceed the maximum.');
      return;
    }
    if (service.type === 'websearch' && String(settings.referencesFile ?? '').trim() === '')
      delete settings.referencesFile;
    saving = true;
    try {
      const payload: SettingsChange = { revision, settings };
      if (service.type === 'websearch' && provider !== 'auto' && key) payload.key = key;
      await onsave(service.id, payload);
      // The write has been acknowledged even if the subsequent state read fails.
      key = '';
      saved = true;
      awaitingSnapshot = list;
      await onreload();
    } catch (e) {
      error = readableError(e, t);
    } finally {
      saving = false;
    }
  }
</script>

<form
  onsubmit={submit}
  oninput={() => {
    saved = false;
    error = '';
  }}
>
  <fieldset class="form-shell" disabled={saving || awaitingSnapshot !== null}>
    {#if service.type === 'materials'}
      <div class="settings-rows">
        <label class="field">{t('资料目录', 'Corpus directory')}
          <input required class="path" bind:value={draft.root} />
        </label>
        {#each fields as [k, zh, en, min, max]}
          <label class="field">{t(zh, en)}
            <input type="number" {min} {max} required step="1" value={draft[k]}
              oninput={(e) => (draft[k] = e.currentTarget.valueAsNumber)} />
          </label>
        {/each}
      </div>
    {:else}
      <section class="provider-layout">
        <fieldset class="provider-list">
          <legend>{t('搜索后端', 'Search backend')}</legend>
          {#each providers as [id, label]}
            <label class:selected={provider === id}>
              <span>{id === 'auto' ? 'auto' : label}</span><input
                type="radio"
                name="provider"
                checked={provider === id}
                onchange={() => {
                  draft.provider = id;
                  key = '';
                  saved = false;
                }}
              />
            </label>
          {/each}
        </fieldset>
        <div class="provider-detail">
          <h2>{t('后端配置', 'Backend settings')}</h2>
          <dl class="context-line">
            <dt>{t('所选后端', 'Selected backend')}</dt>
            <dd>{providers.find((p) => p[0] === provider)?.[1] ?? provider}</dd>
          </dl>
          <label class="field"
            >{t('推荐清单 JSON 路径', 'Reference list JSON path')}<input
              class="path"
              value={draft.referencesFile ?? ''}
              oninput={(e) => (draft.referencesFile = e.currentTarget.value)}
            /></label
          >
          {#if provider !== 'auto'}
            <div class="key-heading">
              <strong>{t('共享 API 密钥', 'Shared API key')}</strong><span
                class="status"
                class:running={list.configuredKeys[provider]}
                ><span></span>{list.configuredKeys[provider]
                  ? t('已配置', 'Configured')
                  : t('未配置', 'Unconfigured')}</span
              >
            </div>
            <label class="field"
              >{list.configuredKeys[provider]
                ? t('替换密钥', 'Replace key')
                : t('输入密钥', 'Enter key')}
              <input
                type="password"
                autocomplete="new-password"
                spellcheck="false"
                maxlength="8192"
                bind:value={key}
                placeholder={list.configuredKeys[provider]
                  ? t('留空保留已有密钥', 'Leave blank to keep the saved key')
                  : ''}
              /></label
            >
            <p class="quiet">
              {t(
                '同一用户数据目录下使用此后端的实例共用密钥。更换后，下次搜索将读取新密钥。',
                'Instances using this backend in the same data directory share this key. They read the new key on their next search.',
              )}
            </p>
            <div>
              <label class="fallback">
                <input type="checkbox" name="fallbackToFree" checked={fallbackToFree}
                  aria-describedby="fallback-note"
                  onchange={(event) => {
                    if (event.currentTarget.checked && base.fallbackToFree === undefined)
                      delete draft.fallbackToFree;
                    else draft.fallbackToFree = event.currentTarget.checked;
                  }} />
                {t('商业搜索不可用时自动使用免费来源', 'Use free search engines if this backend is unavailable')}
              </label>
              <p id="fallback-note" class="quiet">{fallbackToFree
                ? t(
                  '缺少有效密钥或后端故障时，搜索词可能发送给下方启用的第三方免费来源。后端恢复后会自动切回。',
                  'If the key is missing or invalid, or the backend fails, queries may be sent to the third-party free engines enabled below. Search switches back automatically when the backend recovers.',
                )
                : t(
                  '搜索仅使用所选商业后端。缺少有效密钥或后端故障时，搜索会返回错误。',
                  'Search uses only the selected backend and returns an error if a valid key is missing or the backend fails.',
                )}
              </p>
            </div>
          {/if}
          {#if provider === 'auto' || fallbackToFree}
            <AutoEngineOrder catalog={list.autoEngineCatalog} defaults={list.defaultAutoEngineOrder}
              value={draft.autoEngineOrder} {t} onchange={(order) => {
                if (order === undefined) delete draft.autoEngineOrder;
                else draft.autoEngineOrder = order;
                saved = false;
                error = '';
              }} />
          {/if}
        </div>
      </section>
    {/if}
    {#if unapplied || service.error}
      <div class="feedback warning">
        {t(
          '当前运行状态与已保存配置需要核对。',
          'Check the running state against the saved configuration.',
        )}
        {#if service.error}<p>{service.error}</p>{/if}
        {#if service.effectiveSettings}<details>
            <summary>{t('查看实际运行配置', 'Show effective configuration')}</summary>
            <dl class="effective">
              {#each Object.entries(service.effectiveSettings) as [k, v]}<dt>{k}</dt>
                <dd>{Array.isArray(v) ? v.join(' → ') : String(v)}</dd>{/each}
            </dl>
          </details>{/if}
      </div>
    {/if}
    {#if stale}<div class="feedback warning">
        {t('配置已更新，重新载入后可继续编辑。', 'Settings changed elsewhere. Reload before editing.')}
        <button type="button" onclick={reload}>{t('重新载入', 'Reload')}</button>
      </div>{/if}
    {#if changed || unapplied}
      <p class="impact">
        {#if shared.length}{t('保存后将重启以下运行实例', 'Saving restarts these running instances')}
          <strong>{shared.map((s) => s.id).join(' · ')}</strong>{:else}{t(
            '新的配置将在实例下次启动时生效。',
            'New settings take effect the next time the instance starts.',
          )}{/if}
      </p>
    {/if}
    {#if error}<p class="feedback error" role="alert">{error}</p>{/if}
    {#if awaitingSnapshot}<p class="feedback warning" role="status">
      {t('配置已保存，等待读取最新运行状态。', 'Settings saved. Waiting for the latest running state.')}
    </p>{:else if saved && !unapplied && !service.error}<p class="feedback success" role="status">{t('配置已保存。', 'Settings saved.')}</p>{/if}
    <div class="form-actions">
      <button class="primary" disabled={saving || stale || (!changed && !unapplied)}
        >{saving ? t('正在应用…', 'Applying…') : t('保存并应用', 'Save and apply')}</button
      >
    </div>
  </fieldset>
</form>

<style>
  .fallback { display: flex; align-items: center; gap: 7px; margin-bottom: 6px; font-size: 15px; font-weight: 650; }
  .fallback input { accent-color: var(--green); }
</style>
