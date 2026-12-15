<script lang="ts">
  import type { AutoEngine, Localize } from './api';

  let { catalog, defaults, value, t, onchange }: {
    catalog: AutoEngine[];
    defaults: string[];
    value: string[] | undefined;
    t: Localize;
    onchange: (order: string[] | undefined) => void;
  } = $props();
  let order = $derived(value ?? defaults);
  let byId = $derived(new Map(catalog.map((engine) => [engine.id, engine])));
  let available = $derived(catalog.filter((engine) => !order.includes(engine.id)));
  let generalCount = $derived(order.filter((id) => byId.get(id)?.scope === 'general').length);
  let dragging = $state<string | null>(null);

  function move(id: string, target: number) {
    const current = order.indexOf(id);
    if (!generalCount || current < 0 || target < 0 || target >= order.length || current === target) return;
    const next = [...order];
    next.splice(current, 1);
    next.splice(target, 0, id);
    onchange(next);
  }
  function startDrag(event: DragEvent, id: string) {
    if (!event.dataTransfer) return;
    dragging = id;
    event.dataTransfer.effectAllowed = 'move';
    event.dataTransfer.setData('text/plain', id);
  }
  function drop(event: DragEvent, index: number) {
    if (dragging === null) return;
    event.preventDefault();
    move(dragging, index);
    dragging = null;
  }
</script>

<fieldset class="engine-order">
  <legend>{t('免密引擎顺序', 'Search order without an API key')}</legend>
  <label class="defaults">
    <input type="checkbox" checked={value === undefined} disabled={!generalCount && value === undefined}
      onchange={(event) => onchange(event.currentTarget.checked ? undefined : [...order])} />
    {t('使用发行版默认顺序', 'Use release defaults')}
  </label>
  {#if !generalCount}
    <p class="quiet">{catalog.some((engine) => engine.scope === 'general')
      ? t('当前顺序没有启用通用引擎。', 'No general engine is enabled in this order.')
      : t(
          '本版本尚无通过直连质量验证的通用免密引擎。需要搜索时，请选择已配置 API 密钥的后端。已有网址可用 web_open 打开，再用 web_find 查找正文。',
          'No general-purpose engine passed this release’s quality checks without a proxy or an API key. To search, select a backend with a configured API key. If you have a URL, open it with web_open and use web_find to find text on the page.',
        )}</p>
  {/if}
  {#if order.length}
    <ol aria-label={t('已启用的引擎，按尝试顺序排列', 'Enabled engines in search order')}>
      {#each order as id, index (id)}
        {@const engine = byId.get(id)}
        {#if engine}
          {@const lastGeneral = engine.scope === 'general' && generalCount === 1}
          <li draggable={order.length > 1 && generalCount > 0} class:dragging={dragging === id}
            ondragstart={(event) => startDrag(event, id)} ondragend={() => dragging = null}
            ondragover={(event) => { if (dragging !== null) event.preventDefault(); }}
            ondrop={(event) => drop(event, index)}>
            <span class="handle" aria-hidden="true">⠿</span>
            <span class="engine-name">{engine.label}
              {#if engine.scope === 'encyclopedia'}<small>{t('限百科域名', 'Encyclopedia domains only')}</small>{/if}
            </span>
            <button type="button" disabled={!generalCount || index === 0}
              aria-label={t('上移 ' + engine.label, 'Move ' + engine.label + ' up')}
              onclick={() => move(id, index - 1)}>↑</button>
            <button type="button" disabled={!generalCount || index === order.length - 1}
              aria-label={t('下移 ' + engine.label, 'Move ' + engine.label + ' down')}
              onclick={() => move(id, index + 1)}>↓</button>
            <input type="checkbox" role="switch" checked disabled={!generalCount || lastGeneral}
              aria-label={t('启用 ' + engine.label, 'Enable ' + engine.label)}
              title={lastGeneral ? t('至少保留一个通用引擎', 'Keep at least one general engine enabled') : undefined}
              onchange={() => onchange(order.filter((other) => other !== id))} />
          </li>
        {/if}
      {/each}
    </ol>
  {/if}
  {#if available.length}
    <h3>{t('未启用', 'Disabled engines')}</h3>
    <ul aria-label={t('未启用的引擎', 'Disabled engines')}>
      {#each available as engine (engine.id)}
        <li>
          <span class="engine-name">{engine.label}
            {#if engine.scope === 'encyclopedia'}<small>{t('限百科域名', 'Encyclopedia domains only')}</small>{/if}
          </span>
          <input type="checkbox" role="switch" checked={false} disabled={!generalCount && engine.scope !== 'general'}
            aria-label={t('启用 ' + engine.label, 'Enable ' + engine.label)}
            onchange={() => onchange([...order, engine.id])} />
        </li>
      {/each}
    </ul>
  {/if}
</fieldset>

<style>
  .engine-order { min-width: 0; margin: 0; padding: 0; border: 0; }
  legend { font-size: 15px; font-weight: 650; padding: 0; }
  .defaults { display: flex; gap: 7px; align-items: center; margin-block: 9px 12px; font-size: 13px; }
  input { accent-color: var(--green); }
  h3 { margin: 14px 0 6px; color: var(--muted); font-size: 13px; font-weight: 600; }
  ol, ul { padding: 0; margin: 0; list-style: none; border: 1px solid var(--line); border-radius: 7px; }
  li { display: flex; align-items: center; gap: 5px; padding: 7px; font-size: 14px; }
  li + li { border-top: 1px solid var(--line); }
  li[draggable='true'] { cursor: grab; }
  .dragging { background: var(--wash); }
  .handle { color: var(--muted); }
  .engine-name { flex: 1; min-width: 0; overflow-wrap: anywhere; }
  small { display: block; color: var(--muted); }
  button { padding: 3px 6px; min-width: 27px; }
  input[role='switch'] {
    appearance: none; width: 30px; height: 18px; flex: none; margin-inline: 3px;
    padding: 2px; border: 1px solid #728379; border-radius: 10px; background: white; cursor: pointer;
  }
  input[role='switch']::before {
    content: ''; display: block; width: 12px; height: 12px; border-radius: 50%; background: var(--muted);
  }
  input[role='switch']:checked { background: var(--green); border-color: var(--green); }
  input[role='switch']:checked::before { transform: translateX(12px); background: white; }
  input[role='switch']:disabled { opacity: .55; cursor: default; }
  @media (forced-colors: active) {
    input[role='switch'] { appearance: auto; }
    input[role='switch']::before { display: none; }
  }
</style>
