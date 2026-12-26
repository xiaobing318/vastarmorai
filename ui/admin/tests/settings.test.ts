import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createServer } from 'vite';
import { canEditSettings, canRunAction, copySettings, passwordError, sameSettings, type Service } from '../src/api.ts';

test('new passwords count Unicode code points and enforce the UTF-8 byte limit', () => {
  const en = (_zh: string, english: string) => english;
  const check = (value: string) => passwordError(value, value, en);
  assert.notEqual(check('🌱'.repeat(14)), '');
  assert.equal(check('🌱'.repeat(15)), '');
  assert.equal(check('🌱'.repeat(256)), '');
  assert.notEqual(check('🌱'.repeat(256) + 'A'), '');
  assert.notEqual(passwordError('A'.repeat(15), 'B'.repeat(15), en), '');
});

test('a deleted reference file stays pending until it disappears from the running instance', () => {
  const saved = { provider: 'auto' };
  const running = { provider: 'auto', referencesFile: './configure/references.json' };
  assert.equal(sameSettings(saved, running), false);
  assert.equal(sameSettings(running, saved), false);
  assert.equal(sameSettings(saved, { provider: 'auto' }), true);
});

test('field order has no effect and replacing fields or changing limits is detected', () => {
  assert.equal(sameSettings({ root: './docs', maxLimit: 10 }, { maxLimit: 10, root: './docs' }), true);
  assert.equal(sameSettings({ maxLimit: 10 }, { defaultLimit: 10 }), false);
  assert.equal(sameSettings({ maxLimit: 10 }, { maxLimit: 20 }), false);
});

test('auto order uses ordered value equality and drafts do not share the running order', () => {
  const saved = { provider: 'auto', autoEngineOrder: ['first', 'second'] };
  const draft = copySettings(saved);
  assert.equal(sameSettings(saved, draft), true);
  draft.autoEngineOrder!.reverse();
  assert.deepEqual(saved.autoEngineOrder, ['first', 'second']);
  assert.equal(sameSettings(saved, draft), false);
  assert.equal(sameSettings(saved, { provider: 'auto' }), false);
});

test('external additions wait for full restart and removed instances can only be stopped while running', () => {
  const current: Service = {
    id: 'extra-websearch', type: 'websearch', status: 'running', preferredPort: 31814, port: 31816,
    enabled: true, settings: {provider:'auto'}, effectiveSettings: {provider:'auto'}
  };
  const available = (service: Service) => (['start','stop','restart'] as const)
    .filter(action => canRunAction(service, action));
  assert.equal(canEditSettings(current), true);
  assert.deepEqual(available(current), ['stop','restart']);
  const removed: Service = {...current, configurationStatus:'removed'};
  assert.equal(canEditSettings(removed), false);
  assert.deepEqual(available(removed), ['stop']);
  assert.deepEqual(available({...removed,status:'stopped'}), []);
  const pending: Service = {...current,status:'stopped',configurationStatus:'pendingRestart'};
  assert.equal(canEditSettings(pending), false);
  assert.deepEqual(available(pending), []);
});

test('changing the configured type leaves only the old running instance stoppable', () => {
  const previous: Service = {
    id: 'instance', type: 'materials', configuredType: 'websearch', configurationStatus: 'typeChanged',
    enabled: true, status: 'running', port: 31813, preferredPort: 31813,
    settings: {root:'./docs'}, effectiveSettings: {root:'./docs'},
  };
  assert.equal(canEditSettings(previous), false);
  assert.deepEqual((['start','stop','restart'] as const).filter(a => canRunAction(previous, a)), ['stop']);
  assert.deepEqual((['start','stop','restart'] as const).filter(a => canRunAction({...previous, status:'stopped'}, a)), []);
});

test('library reads bound stalled requests and release superseded or unmounted views', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-reads-'));
  let vite: Awaited<ReturnType<typeof createServer>> | undefined;
  context.after(async () => {
    try { await vite?.close(); }
    finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  vite = await createServer({ cacheDir, optimizeDeps: { noDiscovery: true }, server: { middlewareMode: true, watch: null, hmr: false } });
  const { materialReader, materialReadTimeoutMs, libraryError } = await vite.ssrLoadModule('/src/materials.ts');
  const signals: AbortSignal[] = [];
  const held = Promise.withResolvers<unknown>();
  const slow = (path: string, method: string, body: unknown, signal: AbortSignal) => {
    assert.equal(method, 'GET');
    assert.equal(body, undefined);
    signals.push(signal);
    return held.promise;
  };
  const view = new AbortController();
  const read = materialReader(view.signal);
  context.mock.timers.enable({apis: ['setTimeout']});
  try {
    const initial = read(slow, '/materials-sync/settings?options=1');
    context.mock.timers.tick(materialReadTimeoutMs - 1);
    assert.equal(signals[0].aborted, false);
    context.mock.timers.tick(1);
    await assert.rejects(initial, error => /timed out/.test(libraryError(error, (_: string, en: string) => en)));
    assert.equal(signals[0].aborted, true);
    const old = read(slow, '/materials-sync/versions');
    const latest = read(slow, '/materials-sync/status');
    await assert.rejects(old, {name: 'AbortError'});
    assert.equal(signals[1].aborted, true);
    assert.equal(signals[2].aborted, false);
    view.abort();
    await assert.rejects(latest, {name: 'AbortError'});
    await assert.rejects(read(slow, '/materials-sync/status'), {name: 'AbortError'});
    assert.equal(signals[2].aborted, true);
    assert.equal(signals.length, 3);
  } finally {
    held.resolve({});
    context.mock.timers.reset();
  }
});

test('analysis concurrency is optional, localized and read-only even before settings load', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-schedule-'));
  let vite: Awaited<ReturnType<typeof createServer>> | undefined;
  context.after(async () => {
    try { await vite?.close(); }
    finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  vite = await createServer({ cacheDir, optimizeDeps: { noDiscovery: true }, server: { middlewareMode: true, watch: null, hmr: false } });
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: MaterialSchedule } = await vite.ssrLoadModule('/src/MaterialSchedule.svelte');
  function schedule(fields: Record<string, unknown>, language = 'en', ready?: boolean,
                    visionStatus = 'paused', multimodal = false) {
    return render(MaterialSchedule, { props: {
      t: (zh: string, en: string) => language === 'zh' ? zh : en,
      overview: { visionStatus, visionProgress: { done: 1, total: 3, reason: 'Idle', ...fields },
        reasoning: ready === undefined ? undefined : { ready, identity: 'id', multimodal, levels: [] } },
    } }).body;
  }
  const legacy = schedule({});
  assert.match(legacy, /Paused.*1 \/ 3.*Idle/s);
  assert.doesNotMatch(legacy, /Analysis concurrency|Recalibrate/);
  assert.match(schedule({ purpose: 'public_review' }), /Public preview checks.*Paused.*1 \/ 3/s);
  assert.match(schedule({ purpose: 'public_review' }, 'zh'), /公开预览审核.*已暂停.*1 \/ 3/s);
  const text = { reasonCode: 'no_projection', unreleased: 0, reason: 'legacy reason' };
  assert.match(schedule(text, 'zh', true, 'unavailable'), /图片识别不可用，资料理解仅文字.*1 \/ 3.*未配置视觉投影/s);
  assert.match(schedule(text, 'en', true, 'unavailable'), /Image recognition unavailable\. Text analysis available.*visual projector/s);
  const lost = schedule({ reasonCode: 'unreleased', unreleased: 1, reason: 'legacy reason' }, 'en', true, 'unavailable');
  assert.match(lost, /Unavailable.*Automatic analysis is paused/s);
  for (const fallback of [lost, schedule(text, 'en', true), schedule(text, 'en', false, 'unavailable'),
    schedule(text, 'en', true, 'unavailable', true), schedule({ ...text, unreleased: 1 }, 'en', true, 'unavailable'),
    schedule({ ...text, purpose: 'public_review' }, 'en', true, 'unavailable'),
    schedule({ reason: '当前预设未配置视觉投影，仍可处理文字', unreleased: 0 }, 'en', true, 'unavailable')]) {
    assert.doesNotMatch(fallback, /Text analysis available|visual projector/);
  }
  assert.match(schedule({reason: 'Worker failed', unreleased: 1}, 'en', true, 'unavailable'), /Unavailable.*Worker failed/s);
  for (const [calibration, label] of Object.entries({
    ready: 'Calibrated', missing: 'Not calibrated', invalid: 'Calibration invalid',
    unsupported: 'Calibration unsupported', testing: 'Testing concurrency', checking: 'Checking calibration',
  })) {
    const partial = schedule({ calibration, recalibrate: '  ', parallelReason: '  ' });
    assert.ok(partial.includes(label), calibration);
    assert.doesNotMatch(partial, /In flight|Concurrency limit|Current target|Waiting in this batch|Scheduling reason|<code/);
  }
  for (const [parallelReasonCode, phrase] of Object.entries({
    checking: 'verify the model', missing: 'No local calibration', invalid: 'no longer valid',
    unsupported: 'GPU capacity', testing: 'in isolation', ready: 'highest verified concurrency',
    stage_limit: 'current stage and reasoning level', telemetry_stale: 'telemetry has expired', stabilizing: 'consecutive stable samples',
    resource_pressure: 'GPU memory', batch_pressure: 'measured batch usage',
    context_exceeded: 'exceeds the model context', context_wait: 'reserving space for chat',
  })) {
    const fields = {calibration: 'ready', parallelReasonCode, parallelReason: '旧版提示'};
    const translated = schedule(fields);
    assert.ok(translated.includes(phrase), parallelReasonCode);
    assert.doesNotMatch(translated, /旧版提示/);
    assert.match(schedule(fields, 'zh'), /调度原因.*[\u4e00-\u9fff]/s);
  }
  for (const parallelReasonCode of [undefined, 'future', 'constructor', '__proto__']) {
    assert.match(schedule({calibration: 'ready', parallelReasonCode, parallelReason: '未知 <item>'}),
      /Scheduling reason.*未知 &lt;item/s);
  }
  const full = schedule({ calibration: 'ready', parallelLimit: 4, parallelTarget: 2, active: 0, waiting: 3,
    parallelReason: 'Idle', recalibrate: 'vai --test <example>' }, 'zh');
  assert.match(full, /资料理解并发.*已校准.*并发上限.*4.*当前目标.*2.*在途.*0.*本批等待.*3/s);
  assert.equal(full.split('Idle').length, 2);
  assert.match(full, /<code[^>]*>vai --test &lt;example/);
  assert.doesNotMatch(full, /<example>|<input|<select/);
  assert.doesNotMatch(schedule({ calibration: 'invalid', recalibrate: 'stale-command' }, 'zh', false),
    /stale-command|<code/);
  const serial = schedule({ calibration: 'missing', recalibrate: '' }, 'zh', true);
  assert.match(serial, /采用单路处理/);
  assert.doesNotMatch(serial, /<code/);
});

test('reasoning uses only verified native levels and explains pending and automatic modes', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-effort-'));
  let vite: Awaited<ReturnType<typeof createServer>> | undefined;
  context.after(async () => {
    try { await vite?.close(); }
    finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  vite = await createServer({ cacheDir, optimizeDeps: { noDiscovery: true }, server: { middlewareMode: true, watch: null, hmr: false } });
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: ReasoningField } = await vite.ssrLoadModule('/src/ReasoningField.svelte');
  const model = { model: '文本 <img>', identity: 'worker', ready: true, levels: ['brief', 'full'], multimodal: true,
    effectiveByStage: {validity: 'brief', understand: 'full', verify: 'full', public_review: 'full'},
    actualByStage: {validity: 'brief', verify: 'full'} };
  function field(overrides: Record<string, unknown>, language = 'en', effort = 'auto', identity = 'worker') {
    const saved = {validityEffort: 'auto', reasoningEffort: 'auto', reviewEffort: 'auto', previewEffort: 'auto', reasoningModel: ''};
    return render(ReasoningField, { props: {
      t: (zh: string, en: string) => language === 'zh' ? zh : en, saved,
      model: { ...model, ...overrides }, draft: {...saved, reasoningEffort: effort, reasoningModel: identity},
      disabled: false, onchoose: () => {},
    } }).body;
  }
  const native = field({confirmation: {effort: 'full', reason: '初筛不确定'}});
  assert.match(native, /Model capabilities verified/);
  assert.match(native, /Text and images.*Auto · low or lowest.*brief.*full.*Effective effort.*brief/s);
  assert.match(native, /Document analysis.*Auto · Highest supported.*Effective effort.*full/s);
  assert.match(native, /Fact verification.*Last sent.*full.*Public preview checks.*Last sent.*—/s);
  assert.match(native, /Empty result check.*full.*inconclusive/s);
  assert.equal((native.match(/<select/g) ?? []).length, 4);
  for (const name of ['validityEffort','reasoningEffort','reviewEffort','previewEffort']) {
    assert.ok(native.includes('name="' + name + '"'));
    assert.ok(native.includes('for="' + name + '"'));
  }
  assert.doesNotMatch(native, /<img>|xhigh|budget/);
  const automatic = field({levels: [], effectiveByStage: {validity: '', understand: ''}, actualByStage: {}, multimodal: false}, 'zh');
  assert.match(automatic, /仅文字.*不另设预算.*<select[^>]*disabled.*自动.*模型默认/s);
  const waiting = field({ready: false, reason: 'Waiting for worker', notice: 'Model changed', actualByStage: {}});
  assert.match(waiting, /Verifying.*Model changed.*Waiting for worker/s);
  assert.doesNotMatch(waiting, /value="brief"|value="full"|>brief<|>full</);
  const pending = field({ready: false, actualByStage: {}}, 'zh', 'low');
  assert.match(pending, /<select[^>]*disabled.*<option[^>]*value=""[^>]*disabled[^>]*>.*low · 待核验.*生效档位.*—/s);
  assert.doesNotMatch(pending, /value="low"|不再支持|已保存|brief|full/);
  const draft = field({ready: false, levels: []}, 'en', 'high');
  assert.match(draft, /high · Verifying.*Effective effort.*—/s);
  assert.doesNotMatch(draft, /value="high"|no longer valid/i);
  const changed = field({}, 'en', 'brief', 'different');
  assert.match(changed, /Select a level.*brief.*no longer valid/s);
  assert.doesNotMatch(changed, /Verifying/);
  assert.match(field({}, 'en', 'brief'), /lower level may reduce accuracy/);
});

test('collection and shared settings isolate edits and retain only supported model bindings', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-patches-'));
  const vite = await createServer({ cacheDir, optimizeDeps: { noDiscovery: true }, server: { middlewareMode: true, watch: null, hmr: false } });
  context.after(async () => {
    try { await vite.close(); } finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  const { settingsPatch, chooseEffort, canSubmitEfforts } = await vite.ssrLoadModule('/src/material-settings.ts');
  const model = {identity: 'a', ready: true, levels: ['tiny', 'high']};
  const saved = {enabled: true, dailyAt: '03:00', requestsPerSecond: 4, maxVersions: 3, validityEffort: 'auto',
    reasoningEffort: 'auto', reviewEffort: 'auto', previewEffort: 'auto', reasoningModel: ''};
  const draft = {...saved, dailyAt: '04:00', maxVersions: 2};
  const patch = () => settingsPatch(saved, draft, 'shared');
  chooseEffort(draft, 'validity', 'low', model);
  assert.deepEqual(patch(), {maxVersions: 2});
  for (const stage of ['validity', 'understand', 'verify', 'public_review']) chooseEffort(draft, stage, 'tiny', model);
  assert.deepEqual(settingsPatch(saved, draft, 'official'), {dailyAt: '04:00'});
  assert.deepEqual(patch(), {maxVersions: 2, validityEffort: 'tiny', reasoningEffort: 'tiny',
    reviewEffort: 'tiny', previewEffort: 'tiny', reasoningModel: 'a'});
  assert.equal(canSubmitEfforts(patch(), draft, model), true);
  assert.equal(canSubmitEfforts(patch(), draft, {...model, ready: false}), false);
  assert.equal(canSubmitEfforts(patch(), draft, {...model, identity: 'b'}), false);
  const prior = {...draft};
  chooseEffort(draft, 'verify', 'auto', {...model, ready: false});
  const reset = settingsPatch(prior, draft, 'shared');
  assert.deepEqual(reset, {reviewEffort: 'auto', reasoningModel: 'a'});
  assert.equal(canSubmitEfforts(reset, draft, {...model, ready: false}), true);
  chooseEffort(draft, 'verify', 'high', {...model, identity: 'b'});
  assert.deepEqual(patch(), {maxVersions: 2, reviewEffort: 'high', reasoningModel: 'b'});
  chooseEffort(draft, 'verify', 'auto', model);
  assert.equal(draft.reasoningModel, '');
  assert.deepEqual(patch(), {maxVersions: 2});
});

test('task reports require the submitted ID and timeouts never replay an uncertain write', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-reports-'));
  const vite = await createServer({ cacheDir, optimizeDeps: { noDiscovery: true }, server: { middlewareMode: true, watch: null, hmr: false } });
  context.after(async () => {
    try { await vite.close(); } finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  const { writeMaterial, readReport, materialReadTimeoutMs, materialWriteTimeoutMs } = await vite.ssrLoadModule('/src/materials.ts');
  const { signal } = new AbortController();
  const { promise, resolve } = Promise.withResolvers<unknown>();
  const calls: string[] = [];
  const held = (path: string, method: string) => { calls.push(method + ' ' + path); return promise; };
  context.mock.timers.enable({apis: ['setTimeout']});
  try {
    assert.equal(materialReadTimeoutMs, 12_000);
    const report = readReport(held, 'one / two', signal);
    const write = writeMaterial(held, '/materials-sync/update', {}, signal);
    context.mock.timers.tick(materialReadTimeoutMs);
    await assert.rejects(report, {code: 'materials_read_timeout'});
    context.mock.timers.tick(materialWriteTimeoutMs);
    await assert.rejects(write, {code: 'materials_write_unknown'});
    resolve({taskId: 'late'});
    assert.deepEqual(calls, ['GET /materials-sync/report?id=one%20%2F%20two', 'POST /materials-sync/update']);
    await assert.rejects(readReport(async () => ({id: 'other', status: 'success'}), 'first', signal),
      {code: 'materials_report_mismatch'});
    await assert.rejects(writeMaterial(async () => { throw new TypeError('offline'); }, 'test', {}, signal),
      {code: 'materials_write_unknown'});
  } finally {
    context.mock.timers.reset();
  }
});

test('the workbench distinguishes active and latest and never invents counts during loading', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-workbench-'));
  const vite = await createServer({ cacheDir, optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false } });
  context.after(async () => {
    try { await vite.close(); } finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: MaterialWorkbench } = await vite.ssrLoadModule('/src/MaterialWorkbench.svelte');
  const { default: MaterialEvidence } = await vite.ssrLoadModule('/src/MaterialEvidence.svelte');
  const { primaryView, primary, viewLabel } = await vite.ssrLoadModule('/src/material-views.ts');
  const t = (zh: string, en: string) => en;
  assert.deepEqual(primary.map((key: string) => viewLabel(key, t, true)), [
    'Workbench', 'Official website', 'Imports', 'Tasks & review', 'Shared settings']);
  for (const key of ['reviews', 'jobs', 'importReviews', 'history', 'analysis']) assert.equal(primaryView(key), 'reviews');
  assert.equal(primaryView('collection'), 'browse');
  const active = {version: 1, versionName: '2026-12-25', assetBytes: 1024, documentCount: 61, verifiedCount: 8};
  const latest = {...active, version: 2, versionName: '2026-12-26'};
  const html = render(MaterialWorkbench, { props: { t, active, latest, library: {items: [latest, active]},
    data: {reviewCounts: {pending: 22}}, revision: 0 } }).body;
  assert.match(html, /Active version.*2026-12-25.*Newest version.*2026-12-26/s);
  assert.match(html, /Website facts to review.*22.*Imported facts to review.*—.*Recent tasks/s);
  const item = {kind: 'fact', index: 1, row: 7, decision: 'supported', stage: 'verify', evidence: 0, withheld: true};
  const evidence = render(MaterialEvidence, { props: { t, onreview: () => {}, part: {proofs: [item],
    candidates: ['other', '<img>'], rows: [6, 7], actualByStage: {confirm: 'high'}, confirmReason: '初筛不确定'} } }).body;
  assert.match(evidence, /Empty result check.*high.*inconclusive.*Source row 7.*&lt;img.*Approval deferred.*Approve and publish/s);
  assert.match(evidence, /View candidates awaiting verification.*other.*Reject/s);
  assert.doesNotMatch(evidence, /<img>|Revoke approval/);
  const { default: MaterialProcessing } = await vite.ssrLoadModule('/src/MaterialProcessing.svelte');
  const missing = {candidates: ['unsubmitted'], proofs: [], unreviewedText: [[1, 3]],
    text: '好<>', actualByStage: {understand: 'low'}};
  const processing = render(MaterialProcessing, {props: {t, item: {reasoningEffort: 'medium',
    fragments: [missing, {actualByStage: {understand: 'high'}}]}}}).body;
  assert.match(processing, /Unreviewed text.*Awaiting verification.*setting at publication.*medium.*Mixed.*low \/ high/s);
  for (const onreview of [undefined, () => {}]) {
    const gap = render(MaterialEvidence, {props: {t, onreview, part: missing}}).body;
    assert.match(gap, /cannot be approved directly.*Characters 2–3.*&lt;.*Awaiting verification.*1/s);
    assert.match(gap, onreview ? /Reanalyze/ : /Update now/);
    assert.equal(gap.includes('Reject'), !!onreview);
    assert.doesNotMatch(gap, /Approve and publish|Revoke approval|Fact verification/);
  }
});

test('the MCP workspace lists every instance in API order and renders editable or read-only details', async (context) => {
  const vite = await createServer({ server: { middlewareMode: true, watch: null, hmr: false } });
  context.after(() => vite.close());
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: McpServers } = await vite.ssrLoadModule('/src/McpServers.svelte');
  const base: Service = {
    id: 'disabled', type: 'websearch', enabled: false, status: 'stopped',
    settings: { provider: 'auto' }, preferredPort: 31814, port: null, effectiveSettings: null,
  };
  const services: Service[] = [
    base,
    { ...base, id: 'removed', configurationStatus: 'removed', status: 'running', port: 31900 },
    { ...base, id: 'pending', configurationStatus: 'pendingRestart' },
    { ...base, id: 'changed', configurationStatus: 'typeChanged', configuredType: 'materials' },
  ];
  function detail(selectedId: string | null, instances = services, language: 'zh' | 'en' = 'en'): string {
    return render(McpServers, { props: {
      list: { services: instances, revision: '1', configuredKeys: {}, autoEngineCatalog: [], defaultAutoEngineOrder: [] },
      selectedId, busy: false,
      t: (zh: string, en: string) => language === 'zh' ? zh : en,
    } }).body;
  }

  const editable = detail('disabled');
  assert.deepEqual([...editable.matchAll(/id="mcp-instance-([^"]+)"/g)].map(match => match[1]),
    services.map(service => service.id));
  assert.match(editable, /Save and apply/);
  assert.match(editable, /No general-purpose engine passed.*without a proxy or an API key.*configured API key.*web_open.*web_find/s);
  assert.match(detail('disabled', services, 'zh'), /尚无通过直连质量验证的通用免密引擎.*已配置 API 密钥的后端.*web_open.*web_find/s);
  assert.doesNotMatch(editable, /name="fallbackToFree"/);
  const commercial = { ...base, settings: { provider: 'deepseek' } };
  const defaultFallback = detail('disabled', [commercial]);
  assert.match(defaultFallback, /name="fallbackToFree"[^>]*checked/);
  assert.match(defaultFallback, /third-party free engines.*switches back automatically/s);
  assert.match(detail('disabled', [commercial], 'zh'), /同一用户数据目录.*第三方免费来源.*自动切回/s);
  const noFallback = detail('disabled', [{ ...base, settings: { provider: 'deepseek', fallbackToFree: false } }]);
  assert.match(noFallback, /Search uses only the selected backend/);
  assert.doesNotMatch(noFallback, /name="fallbackToFree"[^>]*checked|engine-order/);
  for (const [id, reason] of [
    ['removed', 'removed from the configuration'],
    ['pending', 'Restart the service manager to edit'],
    ['changed', 'instance type has changed'],
  ]) {
    const readonly = detail(id);
    assert.ok(readonly.includes(reason));
    assert.doesNotMatch(readonly, /<form\b/);
    assert.ok(readonly.includes(id === 'removed' ? '<dd>31900</dd>' : '<dd>—</dd>'));
  }
  assert.match(detail(null, []), /No MCP instances are available/);
});
