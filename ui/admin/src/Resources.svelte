<script lang="ts">
  import { onMount } from 'svelte';
  import { readableError, statusLabel, type Localize } from './api';
  import ResourceSettings from './ResourceSettings.svelte';
  import ResourceTrend from './ResourceTrend.svelte';
  import {
    bytes, currentModel, known, measure, mergeResources, modelKey, modelsWithRates, percent, resourcePolling, resourceReader,
    stale, timeOf, trendStart, type Metric, type Model, type Reading, type ResourceReport,
    type MonitorSettings, type MonitorValues,
  } from './resources';
  import './resources.css';

  let { t, request }: {
    t: Localize;
    request: <T>(path: string, method: string, body?: unknown, signal?: AbortSignal) => Promise<T>;
  } = $props();

  let report = $state.raw<ResourceReport>();
  let error = $state.raw<unknown>();
  let settings = $state.raw<MonitorSettings>();
  let settingsError = $state.raw<unknown>();
  let checking = $state(false);
  const minutes = $derived(report?.windowMinutes ?? 5);
  let now = $state(Date.now() / 1000);
  const samples = $derived(report?.samples ?? []);
  const latest = $derived(samples.at(-1));
  const interval = $derived(report?.intervalSeconds ?? 0.5);
  const start = $derived(trendStart(samples, minutes * 60));
  const withRates = $derived(modelsWithRates(samples, minutes * 60));
  const hostOld = $derived(!!error || !!report?.stale || stale(latest?.at, now));
  const servicesOld = $derived(!!error || !!report?.servicesStale || stale(report?.servicesAt, now));
  const requestsOld = $derived(!!error || !!report?.requestsStale || stale(report?.requestsAt, now));

  let cursor: string | undefined;
  let active = false;
  let saving = false;
  const polling = resourcePolling(refresh);

  const reader = resourceReader(
    async signal => {
      const path = cursor ? '/resources?cursor=' + encodeURIComponent(cursor) : '/resources';
      const data = await request<ResourceReport>(path, 'GET', undefined, signal);
      let config = settings, failure: unknown;
      if (checking || !cursor || settingsError || data.revision !== config?.activeRevision) {
        try {
          config = await request<MonitorSettings>('/resource-settings', 'GET', undefined, signal);
        } catch (e) {
          failure = e ?? new Error('Settings unavailable');
        }
      }
      return { data, config, failure };
    },
    ({ data, config, failure }) => {
      checking = false;
      report = mergeResources(report, data);
      settings = config;
      settingsError = failure;
      cursor = data.cursor;
      now = Date.now() / 1000;
      error = undefined;
      polling.settled(data.intervalSeconds * 1000, !!failure);
    },
    reason => {
      checking = false;
      error = reason;
      polling.settled(interval * 1000, true);
    },
  );

  function refresh() {
    if (!active || document.hidden || saving) return;
    now = Date.now() / 1000;
    void reader.read();
  }

  function retry() {
    if (active && !document.hidden && !saving) polling.start(interval * 1000);
  }

  function recheck() {
    if (checking || !active || document.hidden || saving) return;
    reader.cancel();
    checking = true;
    retry();
  }

  async function save(values: MonitorValues, revision: string) {
    saving = true;
    polling.stop();
    reader.cancel();
    try {
      settings = await request<MonitorSettings>('/resource-settings', 'PUT',
        { settings: values, revision }, AbortSignal.timeout(12_000));
      settingsError = undefined;
    } finally {
      saving = false;
      cursor = undefined;
      if (active && !document.hidden) polling.start(settings?.settings.intervalMs ?? interval * 1000);
    }
  }

  onMount(() => {
    active = true;
    function visibility() {
      polling.stop();
      if (document.hidden) {
        reader.cancel();
        cursor = undefined;
        return;
      }
      retry();
    }
    visibility();
    document.addEventListener('visibilitychange', visibility);
    return () => {
      active = false;
      polling.stop();
      document.removeEventListener('visibilitychange', visibility);
      reader.cancel();
    };
  });

  const load = (n: Reading) => measure(n, '%');
  const speed = (n: Reading) => measure(n, ' tok/s');
  const traffic = (n: Reading) => bytes(n, true);
  const temperature = (n: Reading) => measure(n, ' °C');
  const watts = (n: Reading) => measure(n, ' W');
  const gpuMetrics = $derived([
    { field: 'usage', label: t('GPU 负载', 'GPU load'), format: load },
    { field: 'vramUsed', label: t('显存已用', 'VRAM used'), format: bytes },
    { field: 'powerWatts', label: t('功耗', 'Power'), format: watts },
  ] as const);
  let gpuField = $state<'usage' | 'vramUsed' | 'powerWatts'>('usage');
  const gpuMetric = $derived(gpuMetrics.find(m => m.field === gpuField)!);

  function modelTitle(model: Model) {
    const name = model.name || t('未知模型', 'Unknown model');
    if (model.role === 'main') return t('主模型', 'Main model') + ' · ' + name;
    if (model.role === 'embedding') return t('嵌入模型', 'Embedding model') + ' · ' + name;
    return name;
  }

  function status(value: string | null | undefined) {
    switch (value) {
      case 'loaded': return t('已加载', 'Loaded');
      case 'unloaded': return t('未加载', 'Unloaded');
      case 'loading': return t('加载中', 'Loading');
      case 'sleeping': return t('休眠', 'Sleeping');
      case 'restarting': return t('重启中', 'Restarting');
      case 'backoff': return t('等待重试', 'Retry pending');
      default: return statusLabel(value || 'unknown', t);
    }
  }

  function route(value?: string | null) {
    switch (value) {
      case 'llama_completion': return t('模型生成', 'Generation');
      case 'llama_embedding': return t('向量嵌入', 'Embedding');
      case 'llama_other': return t('其他模型请求', 'Other inference');
      case 'mcp': return 'MCP';
      default: return t('其他', 'Other');
    }
  }

  function outcome(value?: string | null) {
    switch (value) {
      case 'complete': return t('已完成', 'Complete');
      case 'incomplete': return t('未完成', 'Incomplete');
      case 'cancelled': return t('已取消', 'Cancelled');
      case 'client_disconnected': return t('客户端断开', 'Disconnected');
      case 'error': return t('出错', 'Error');
      default: return t('未知', 'Unknown');
    }
  }
</script>

{#snippet stamp(at: Reading, old: boolean)}
  <span class="res-stamp" class:old>
    {known(at) ? old ? t('上次数据', 'Last known') : t('已更新', 'Updated') : t('暂无数据', 'No data')}
    {#if known(at)}{timeOf(at)}{/if}
  </span>
{/snippet}

{#snippet graph(label: string, metric: Metric, format: (v: number) => string, ceiling: number | undefined)}
  <ResourceTrend {samples} {metric} {label} {format} {interval} seconds={minutes * 60} {ceiling} />
{/snippet}

{#snippet meter(value: Reading)}
  <div class="res-track" aria-hidden="true" class:unknown={!known(value)}>
    {#if known(value)}<span style:width={Math.max(0, Math.min(value, 100)) + '%'}></span>{/if}
  </div>
{/snippet}

{#snippet stat(label: string, value: Reading, unit: string)}
  {#if known(value)}<span>{label} <b>{measure(value, unit)}</b></span>{/if}
{/snippet}

{#snippet throughput(model: Model, name: string, values: Model | undefined)}
  {#each ['promptTps', 'generationTps'] as field}
    {@const prefill = field === 'promptTps'}
    {@const label = prefill ? t('预填吞吐', 'Prefill throughput') : t('生成吞吐', 'Generation throughput')}
    <div class="res-cell" class:blue={prefill}>
      <h4>{label}</h4>
      {#if values}<strong>{speed(prefill ? values.promptTps : values.generationTps)}</strong>{/if}
      <ResourceTrend samples={withRates.get(modelKey(model)!) ?? []} timeline={samples}
        metric={point => prefill ? point.promptTps : point.generationTps}
        label={name + ' ' + label} format={speed} interval={5} seconds={minutes * 60} />
      {#if values}
        <p>{t('原生均值', 'Native average')} {speed(prefill ? values.nativePromptTps : values.nativeGenerationTps)}</p>
      {/if}
    </div>
  {/each}
{/snippet}

<section class="resource-page">
  <header class="res-heading">
    <div>
      <h1>{t('资源监控', 'Resource monitor')}</h1>
      <div class="res-meta">
        {#if report}{@render stamp(latest?.at, hostOld)}{/if}
        <span>{minutes} {t('分钟窗口', 'min window')} · {interval} {t('秒刷新', 's interval')}</span>
        <span>{t('历史保留 10 分钟', '10 min retention')}</span>
        <span>{t('— 表示暂无读数', '— means no reading')}</span>
      </div>
    </div>
    {#if latest && known(start)}
      <p class="quiet">{start < latest.at ? timeOf(start, latest.at) + ' – ' + timeOf(latest.at) : t('首次采样', 'First sample')}</p>
    {/if}
  </header>

  {#if settings}
    <ResourceSettings {t} config={settings} {save} {checking} {recheck} unavailable={!!settingsError} />
  {/if}
  {#if settingsError}
    <p class="feedback warning res-settings-error" role="status">
      {t('暂时无法读取监控设置，保存已暂停。', 'Saving is paused while the monitoring settings are unavailable.')}
      {readableError(settingsError, t)}
      <button class="text-action" onclick={retry}>{t('重试', 'Retry')}</button>
    </p>
  {/if}
  {#if report}
    {@const storage = report.storage}
    <div class="res-meta res-storage">
      <span class="res-state" class:live={storage.state === 'ok'}>
        {t('监控数据库', 'Monitor database')}
        {storage.state === 'pending' ? t('等待写入', 'Waiting for write') : statusLabel(storage.state, t)}
      </span>
      <span>{t('上次写入', 'Last write')} {timeOf(storage.lastWriteAt)}</span>
      {#if storage.dropped}
        <span>{t('丢失记录', 'Dropped records')} {measure(storage.dropped)}</span>
      {/if}
    </div>
    {#if storage.state === 'degraded'}
      <p class="feedback warning" role="status">
        {t('监控数据库异常。当前仍在采集，部分历史可能无法保存。', 'Monitoring continues in memory. Some history may not be saved.')}
      </p>
    {/if}
  {/if}

  {#if error}
    <div class="feedback warning" role="status">
      {readableError(error, t)}
      <button class="text-action" onclick={retry}>{t('重试', 'Retry')}</button>
    </div>
  {:else if !report}
    <p class="center-state" role="status">{t('正在读取资源…', 'Loading resources…')}</p>
  {:else if !latest}
    <p class="quiet" role="status">{t('等待首次主机采样。', 'Waiting for the first host sample.')}</p>
  {:else if hostOld}
    <p class="feedback warning" role="status">
      {t('主机采样已过期，暂时显示上次读数。', 'Host samples are stale. Showing the last known readings.')}
    </p>
  {/if}

  {#if latest}
    <h2 class="res-section">{t('主机', 'Host')}</h2>
    <section class="panel">
      <div class="res-host-grid">
        <div class="res-cell">
          <h3>CPU</h3>
          <strong>{load(latest.cpuPercent)}</strong>
          {@render graph('CPU', s => s.cpuPercent, load, 100)}
          <p>{t('逻辑处理器', 'Logical CPUs')} {measure(latest.logicalCpus)}</p>
        </div>
        <div class="res-cell">
          <h3>{t('内存使用率', 'RAM usage')}</h3>
          <strong>{load(percent(latest.ramUsed, latest.ramTotal))}</strong>
          {@render graph(t('内存使用率', 'RAM usage'), s => percent(s.ramUsed, s.ramTotal), load, 100)}
          <p>{bytes(latest.ramUsed)} / {bytes(latest.ramTotal)}</p>
          <p>{t('可用', 'Available')} {bytes(latest.ramAvailable)}</p>
        </div>
        <div class="res-cell blue">
          <h3>{t('磁盘读取', 'Disk read')}</h3>
          <strong>{traffic(latest.readBps)}</strong>
          {@render graph(t('磁盘读取', 'Disk read'), s => s.readBps, traffic, undefined)}
        </div>
        <div class="res-cell blue">
          <h3>{t('磁盘写入', 'Disk write')}</h3>
          <strong>{traffic(latest.writeBps)}</strong>
          {@render graph(t('磁盘写入', 'Disk write'), s => s.writeBps, traffic, undefined)}
        </div>
      </div>
      {#each latest.volumes ?? [] as volume}
        <div class="res-volume">
          <h3>{(volume.roles ?? []).map(role => role === 'models' ? t('模型卷', 'Model volume') :
            role === 'data' ? t('数据卷', 'Data volume') : t('其他卷', 'Other volume')).join(' / ')}</h3>
          <div>
            {@render meter(percent(volume.free, volume.total))}
            {@render stamp(latest.volumesAt, hostOld || !!latest.volumesStale || stale(latest.volumesAt, now))}
          </div>
          <p>{t('可用', 'Free')} <b>{bytes(volume.free)}</b> / {bytes(volume.total)}</p>
        </div>
      {/each}
    </section>

    <div class="res-row res-section">
      <h2>{t('显卡', 'GPUs')}</h2>
      {#if latest.gpus?.length}
        <div class="res-switch res-gpu-mode" role="radiogroup" aria-label={t('显卡趋势', 'GPU trend')}>
          {#each gpuMetrics as metric}
            <label>
              <input type="radio" name="gpu-trend" value={metric.field} bind:group={gpuField} />
              <span>{metric.label}</span>
            </label>
          {/each}
        </div>
      {/if}
    </div>
    <div class="res-gpus">
      {#each latest.gpus ?? [] as gpu}
        {@const id = gpu.pci || t('地址未知', 'Unknown address')}
        {@const capacity = known(gpu.vramTotal) && gpu.vramTotal > 0 ? gpu.vramTotal : undefined}
        <section class="panel res-gpu">
          <div class="res-row">
            <h3 class="mono">{id}</h3>
            <span>PCIe {gpu.linkSpeed?.replace(/ PCIe$/, '') || '—'} × {measure(gpu.linkWidth)}
              {@render stamp(gpu.linkAt, hostOld || stale(gpu.linkAt, now))}
            </span>
          </div>
          <dl class="res-gauges">
            {#each gpuMetrics as metric}
              <div class:selected={metric.field === gpuField}>
                <dt>{metric.label}</dt>
                <dd>{metric.format(gpu[metric.field])}</dd>
              </div>
            {/each}
          </dl>
          {@render graph(id + ' ' + gpuMetric.label,
            s => gpu.pci ? s.gpus?.find(g => g.pci === gpu.pci)?.[gpuField] : null,
            gpuMetric.format, gpuField === 'usage' ? 100 : gpuField === 'vramUsed' ? capacity : undefined)}
          <p class="res-row">
            {t('显存', 'VRAM')} <b>{bytes(gpu.vramUsed)} / {bytes(gpu.vramTotal)}</b>
          </p>
          {@render meter(percent(gpu.vramUsed, gpu.vramTotal))}
          <dl class="res-sensors">
            <div><dt>{t('核心', 'GPU')}</dt><dd>{temperature(gpu.temperature)}</dd></div>
            <div><dt>{t('热点', 'Hotspot')}</dt><dd>{temperature(gpu.hotspot)}</dd></div>
            <div><dt>{t('显存', 'Memory')}</dt><dd>{temperature(gpu.memoryTemperature)}</dd></div>
          </dl>
        </section>
      {:else}
        <p class="panel res-empty">{t('暂无可读取的显卡指标。', 'No GPU metrics available.')}</p>
      {/each}
    </div>

    <h2 class="res-section">{t('模型与吞吐', 'Models and throughput')}</h2>
    {#each latest.models ?? [] as model (modelKey(model) ?? model)}
      {@const old = hostOld || stale(model.at, now)}
      {@const slotOld = hostOld || stale(model.slotsAt, now)}
      {@const values = currentModel(latest, model) ? model : undefined}
      {@const used = !slotOld && model.status === 'loaded' ? model.used : null}
      {@const name = modelTitle(model)}
      {@const key = modelKey(model)}
      {@const history = key && withRates.has(key)}
      {@const compact = !values || !history}
      <section class="panel res-model" class:compact>
        <header class="res-row">
          <h3>{name}</h3>
          <span class="res-state" class:live={!hostOld && !stale(model.statusAt, now) && model.status === 'loaded'}>{status(model.status)}</span>
          {#if compact}
            {@render stat(t('配置总池', 'Configured pool'), model.context, ' tokens')}
            {@render stat(t('槽位', 'Slots'), model.slots, '')}
            {@render stat(t('逻辑占用估算', 'Estimated logical use'), used, ' tokens')}
            {@render stat(t('序列历史高水位', 'Sequence high-water mark'), model.highWater, ' tokens')}
            {@render stat(t('处理中', 'Active'), values?.active, '')}
            {@render stat(t('排队', 'Queued'), values?.queued, '')}
            {@render stat(t('原生预填均值', 'Native prefill average'), values?.nativePromptTps, ' tok/s')}
            {@render stat(t('原生生成均值', 'Native generation average'), values?.nativeGenerationTps, ' tok/s')}
          {/if}
          {@render stamp(model.statusAt, hostOld || stale(model.statusAt, now))}
          {#if history}
            <span>{t('吞吐', 'Throughput')} {@render stamp(model.at, old)}</span>
          {/if}
          {#if known(model.slotsAt)}
            <span>{t('占用', 'Usage')} {@render stamp(model.slotsAt, slotOld)}</span>
          {/if}
        </header>
        {#if !compact}
          <div class="res-model-grid">
            {@render throughput(model, name, values)}
            <div class="res-cell">
              <h4>{t('上下文逻辑占用估算 / 配置总池', 'Estimated logical context use / configured pool')}</h4>
              <strong>{measure(used)} <small>/ {measure(model.context)}</small></strong>
              {@render meter(percent(used, model.context))}
              <p>{t('序列历史高水位', 'Sequence high-water mark')} {measure(model.highWater, ' tokens')}</p>
              <dl class="res-queue">
                <div><dt>{t('处理中', 'Active')}</dt><dd>{measure(values?.active)}</dd></div>
                <div><dt>{t('排队', 'Queued')}</dt><dd>{measure(values?.queued)}</dd></div>
                <div><dt>{t('槽位', 'Slots')}</dt><dd>{measure(model.slots)}</dd></div>
              </dl>
            </div>
          </div>
        {:else if history}
          <details>
            <summary>{t('查看此前的吞吐趋势', 'Show earlier throughput')}</summary>
            <div class="res-history">{@render throughput(model, name, undefined)}</div>
          </details>
        {/if}
      </section>
    {:else}
      <p class="panel res-empty">{t('暂无模型采样。', 'No model samples yet.')}</p>
    {/each}
    {#if withRates.size}
      <p class="res-note">
        {t('吞吐按相邻采样的累计 Token 差计算，长请求可能在槽位释放后才计入。原生均值来自模型服务最近一次读数。',
           'Throughput uses token changes between samples. Long requests may count only after slot release. Native averages come from the last model reading.')}
      </p>
    {/if}
  {/if}

  {#if report}
    <div class="res-row res-section">
      <h2>{t('服务状态', 'Services')}</h2>
      {@render stamp(report.servicesAt, servicesOld)}
    </div>
    <div class="panel res-services">
      {#each report.services ?? [] as service}
        <div class="res-row">
          <h3>{service.id}</h3>
          <span class="res-state" class:live={!servicesOld && ['ready', 'running'].includes(service.status ?? '')}>
            {status(service.status)}
          </span>
          <span>{t('自动恢复尝试', 'Recovery attempts')} {measure(service.restarts)}</span>
        </div>
      {:else}
        <p class="res-empty">{t('暂无服务状态。', 'Service status unavailable.')}</p>
      {/each}
    </div>
    <div class="res-row res-section">
      <h2>{t('最近请求', 'Recent requests')}</h2>
      {@render stamp(report.requestsAt, requestsOld)}
    </div>
    <div class="panel res-requests">
      {#if report.requests?.length}
        <table>
          <thead>
            <tr>
              <th scope="col">{t('结束时间', 'Ended')}</th>
              <th scope="col">{t('请求类型', 'Request')}</th>
              <th scope="col">HTTP</th>
              <th scope="col">{t('结果', 'Outcome')}</th>
              <th scope="col">{t('耗时', 'Duration')}</th>
              <th scope="col">{t('请求大小', 'In')}</th>
              <th scope="col">{t('响应大小', 'Out')}</th>
            </tr>
          </thead>
          <tbody>
            {#each report.requests.slice(0, 20) as row}
              <tr>
                <td>{timeOf(row.at)}{#if row.previousRun} <small>{t('重启前', 'Before restart')}</small>{/if}</td>
                <td>{route(row.route)}</td>
                <td class:failure={known(row.status) && row.status >= 400}>{measure(row.status)}</td>
                <td class:failure={row.outcome === 'error'}>{outcome(row.outcome)}</td>
                <td>{measure(row.durationMs, ' ms')}</td>
                <td>{bytes(row.requestBytes)}</td>
                <td>{bytes(row.responseBytes)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      {:else}
        <p class="res-empty">{requestsOld ? t('暂时无法读取请求。', 'Requests unavailable.') :
          t('最近 10 分钟内没有已结束的业务请求。', 'No completed requests in the last 10 minutes.')}</p>
      {/if}
    </div>
  {/if}
</section>
