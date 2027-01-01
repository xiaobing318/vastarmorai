import assert from 'node:assert/strict';
import test from 'node:test';
import { adminServer } from './vite-unit.ts';
import { adminReadTimeoutMs, api, canEditSettings, canRunAction, copySettings, passwordError, sameSettings, settingsImpact, type Service } from '../src/api.ts';
import { canDecide, filterReviews, groupReviews, reviewTotals } from '../src/material-reviews.ts';
import type { Reviews } from '../src/materials.ts';

test('admin GET and HEAD deadlines cover stalled headers and both JSON bodies', async context => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const held = Promise.withResolvers<Response>();
  const reads: AbortSignal[] = [];
  let phase = 'headers';
  let bodies = 0;
  context.mock.method(globalThis, 'fetch', async (_: string, options: RequestInit) => {
    reads.push(options.signal!);
    if (phase === 'headers') return held.promise;
    return { ok: phase === 'success', status: phase === 'success' ? 200 : 401,
      json() { bodies++; return held.promise; } };
  });
  for (const [method, stage] of [['GET', 'headers'], ['HEAD', 'headers'], ['GET', 'success'], ['GET', 'error']]) {
    phase = stage;
    const result = api('/services', method);
    await Promise.resolve();
    context.mock.timers.tick(adminReadTimeoutMs - 1);
    assert.equal(reads.at(-1)?.aborted, false);
    context.mock.timers.tick(1);
    await assert.rejects(result, {status: 408, code: 'read_timeout'});
    assert.equal(reads.at(-1)?.aborted, true);
  }
  assert.equal(bodies, 2);
  assert.equal(reads.length, 4);
  held.resolve(Response.json({}));
});

test('scope cancellation wins, completed reads release timers, and a write is never replayed', async context => {
  const view = new AbortController();
  const held = Promise.withResolvers<Response>();
  const calls: RequestInit[] = [];
  context.mock.timers.enable({ apis: ['setTimeout'] });
  context.mock.method(globalThis, 'fetch', async (path: string, options: RequestInit) => {
    calls.push(options);
    if (path.endsWith('/services')) return Response.json({services: []});
    if (path.endsWith('/session')) return Response.json({error: 'expired'}, {status: 401});
    return held.promise;
  });
  const read = api('/sessions/live', 'GET', undefined, view.signal);
  view.abort();
  await assert.rejects(read, {name: 'AbortError'});
  await assert.rejects(api('/services', 'GET', undefined, view.signal), {name: 'AbortError'});
  assert.equal(calls[0].signal?.aborted, true);
  assert.deepEqual(await api('/services'), {services: []});
  await assert.rejects(api('/session'), {status: 401, code: 'expired'});
  const write = api('/password', 'POST', {});
  context.mock.timers.tick(adminReadTimeoutMs * 2);
  assert.deepEqual(calls.map(call => call.method), ['GET', 'GET', 'GET', 'POST']);
  assert.deepEqual(calls.slice(1).map(call => call.signal?.aborted), [false, false, undefined]);
  held.resolve(new Response(null, {status: 204}));
  await write;
});

test('a cancelled export releases a late ticket without polling or repeating the POST', async context => {
  const vite = await adminServer(context);
  const { download } = await vite.ssrLoadModule('/src/material-download.ts');
  const issued = Promise.withResolvers<{taskId: string}>();
  const view = new AbortController();
  const calls: string[] = [];
  const request = async (path: string, method: string, _body: unknown, signal: AbortSignal) => {
    calls.push(method + ' ' + path);
    if (method === 'POST') return issued.promise;
    if (signal.aborted) calls.push('reused aborted signal');
  };
  const operation = download(request, view.signal, {revision: 'current'});
  view.abort();
  await assert.rejects(operation, {name: 'AbortError'});
  issued.resolve({taskId: 'late'});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ['POST /materials-sync/export', 'DELETE /materials-sync/tickets/late']);
});

test('export cancellation interrupts the polling pause and tolerates failed cleanup', async context => {
  const vite = await adminServer(context);
  const { download } = await vite.ssrLoadModule('/src/material-download.ts');
  const view = new AbortController();
  const calls: string[] = [];
  const request = async (_path: string, method: string) => {
    calls.push(method);
    if (method === 'POST') return {taskId: 'work'};
    if (method === 'GET') return {status: 'pending'};
    throw Error('offline');
  };
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const operation = download(request, view.signal, {revision: 'current'});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ['POST', 'GET']);
  view.abort();
  await assert.rejects(operation, {name: 'AbortError'});
  context.mock.timers.tick(300_000);
  assert.deepEqual(calls, ['POST', 'GET', 'DELETE']);
  calls.length = 0;
  const expired = download(request, new AbortController().signal, {revision: 'current'});
  await new Promise(resolve => setImmediate(resolve));
  context.mock.timers.tick(300_000);
  await assert.rejects(expired, {code: 'materials_download_failed'});
  assert.deepEqual(calls, ['POST', 'GET', 'DELETE']);
});

test('closing a view cancels a ready export even while the local file check is blocked', async context => {
  const vite = await adminServer(context);
  const { download } = await vite.ssrLoadModule('/src/material-download.ts');
  const view = new AbortController();
  const held = Promise.withResolvers<unknown>();
  const calls: string[] = [];
  const request = async (_path: string, method: string) => {
    calls.push(method);
    if (method === 'POST') return {taskId: 'prepared'};
    if (method === 'GET') return {status: 'ready', url: '/vastarmorai/admin/api/materials-sync/download/' + 'a'.repeat(64)};
  };
  const file = {handle: {getFile() { calls.push('check'); return held.promise; }}, lastModified: 1};
  const operation = download(request, view.signal, {revision: 'current'}, file);
  await new Promise(resolve => setImmediate(resolve));
  view.abort();
  await assert.rejects(operation, {name: 'AbortError'});
  held.resolve({size: 0, lastModified: 1});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ['POST', 'GET', 'check', 'DELETE']);
});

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
    enabled: true, restarts: 0, settings: {provider:'auto'}, effectiveSettings: {provider:'auto'}
  };
  const available = (service: Service) => (['start','stop','restart'] as const)
    .filter(action => canRunAction(service, action));
  assert.equal(canEditSettings(current), true);
  assert.deepEqual(available(current), ['stop','restart']);
  for (const status of ['starting', 'stopping', 'unknown']) assert.deepEqual(available({...current, status}), []);
  const removed: Service = {...current, configurationStatus:'removed'};
  assert.equal(canEditSettings(removed), false);
  assert.deepEqual(available(removed), ['stop']);
  assert.deepEqual(available({...removed,status:'stopped'}), []);
  const pending: Service = {...current,status:'stopped',configurationStatus:'pendingRestart'};
  assert.equal(canEditSettings(pending), false);
  assert.deepEqual(available(pending), []);
});

test('shared key impact uses saved providers and distinguishes conditional restarts', () => {
  const first: Service = {
    id: 'first', type: 'websearch', status: 'running', preferredPort: 31814, port: 31814,
    enabled: true, restarts: 0, settings: {provider:'brave'}, effectiveSettings: {provider:'brave'},
  };
  const other = {provider:'exa'};
  const rows: Service[] = [
    first,
    {...first, id: 'saved', effectiveSettings: other},
    {...first, id: 'runtime', settings: other},
    {...first, id: 'replaced', configurationStatus: 'typeChanged'},
    {...first, id: 'removed', configurationStatus: 'removed'},
    {...first, id: 'new', configurationStatus: 'pendingRestart'},
    {...first, id: 'failed', status: 'failed'},
    {...first, id: 'disabled', status: 'failed', enabled: false},
  ];
  assert.deepEqual(settingsImpact(rows, first, first.settings, true), {
    restarts: [], ifKeyChanges: ['first', 'saved'], retries: ['failed'],
  });
  assert.deepEqual(settingsImpact(rows, first, other, true), {
    restarts: ['first'], ifKeyChanges: ['runtime'], retries: [],
  });
  assert.deepEqual(settingsImpact(rows, rows[1], rows[1].settings, false), {
    restarts: ['saved'], ifKeyChanges: [], retries: [],
  });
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
  const vite = await adminServer(context);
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
  const vite = await adminServer(context);
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: MaterialSchedule } = await vite.ssrLoadModule('/src/MaterialSchedule.svelte');
  function schedule(fields: Record<string, unknown>, language = 'en', ready?: boolean,
                    visionStatus = 'paused', multimodal = false, runtime: Record<string, unknown> = {}) {
    return render(MaterialSchedule, { props: {
      t: (zh: string, en: string) => language === 'zh' ? zh : en,
      overview: { ...runtime, visionStatus, visionProgress: { done: 1, total: 3, reason: 'Idle', ...fields },
        reasoning: ready === undefined ? undefined : { ready, identity: 'id', multimodal, levels: [] } },
    } }).body;
  }
  const legacy = schedule({});
  assert.match(legacy, /Paused.*1 \/ 3.*Idle/s);
  assert.doesNotMatch(legacy, /Analysis concurrency|Recalibrate/);
  const pause = '等待业务空闲、索引或资料任务完成';
  const paused = { reason: pause, calibration: 'missing', parallelReasonCode: 'missing' };
  assert.match(schedule(paused), /No local calibration.*Waiting for foreground requests, indexing or material processing to finish/s);
  assert.doesNotMatch(schedule(paused), /等待业务空闲/);
  assert.ok(schedule(paused, 'zh').includes(pause));
  for (const [reason, translated] of [
    ['正在理解官网原文与附件', 'Analyzing official website content and attachments'],
    ['正在核查资料画面是否适合公开', 'Checking whether the image can be shown publicly'],
  ]) {
    const processing = schedule({reason}, 'en', true, 'processing');
    assert.ok(processing.includes(translated) && !processing.includes(reason), reason);
    assert.ok(schedule({reason}, 'zh', true, 'processing').includes(reason));
  }
  assert.ok(schedule({reason: pause, reasonCode: 'future'}).includes(pause));
  assert.ok(schedule({reason: 'constructor'}).includes('constructor'));
  assert.match(schedule({reason: pause + ' <detail>'}), /等待业务空闲、索引或资料任务完成 &lt;detail/);
  assert.match(schedule({reason: '视觉服务暂不可用，稍后重试 (TimeoutError)'}),
    /Vision service temporarily unavailable.*\(TimeoutError\)/);
  for (const detail of ['视觉服务暂不可用，稍后重试 (TimeoutError) 更多', '未知诊断 (TimeoutError)']) {
    assert.ok(schedule({reason: detail}).includes(detail));
  }
  const building = schedule({reason: '等待后台推理槽释放'}, 'en', true, 'paused', true, {
    hybridStatus: 'paused', indexProgress: {done: 2, total: 5, reason: '等待业务空闲或资料更新完成'},
    embeddingReason: '已指定 CPU',
  });
  assert.match(building, /CPU selected.*Waiting for foreground requests or material updates.*background inference slot/s);
  assert.doesNotMatch(building, /等待|指定/);
  const placement = { hybridStatus: 'ready', embeddingDevice: 'ROCm0,ROCm2（15层，投影 CPU）',
    embeddingReason: '显存余量不足，已减少 GPU 负载' };
  assert.match(schedule({}, 'en', true, 'ready', true, placement),
    /ROCm0,ROCm2 \(15 layers, projector on CPU\).*GPU offload was reduced/s);
  assert.ok(schedule({}, 'zh', true, 'ready', true, placement).includes(placement.embeddingDevice));
  const cpu = (embeddingReason: string) => schedule({}, 'en', true, 'ready', true, {
    hybridStatus: 'ready', embeddingDevice: 'CPU', embeddingReason,
  });
  assert.match(cpu('显存估算失败，改用 CPU（保留主模型显存余量后，没有可安全卸载的嵌入层）'),
    /Using the CPU. No embedding layers fit/);
  assert.match(cpu('显存估算失败，改用 CPU（主模型驻留后 0000:03:00.0 空闲显存 1999 MiB，低于预留 2048 MiB）'),
    /0000:03:00.0 has 1999 MiB free.*2048 MiB reserve/);
  assert.match(cpu('GPU 加载、探测或运行失败（TimeoutError），改用 CPU'), /failed \(TimeoutError\). Using the CPU/);
  for (const [reason, expected] of [
    ['无法核对主模型启动参数及显存余量', 'main model startup options'],
    ['显存拟合返回的多卡切分无效', 'invalid multi-GPU split'],
    ['推理设备与 HIP 映射不一致', 'HIP mapping'],
    ['降档前设备或主模型显存余量已变化', 'reduced allocation'],
  ]) {
    const original = '显存估算失败，改用 CPU（' + reason + '）';
    const english = cpu(original);
    assert.ok(english.includes('Using the CPU.') && english.includes(expected) && !english.includes(reason));
    assert.ok(schedule({}, 'zh', true, 'ready', true, {
      hybridStatus: 'ready', embeddingDevice: 'CPU', embeddingReason: original,
    }).includes(original));
  }
  assert.match(cpu('显存余量不足，改用 CPU'), /Insufficient GPU memory. Using the CPU/);
  for (const original of ['显存估算失败，改用 CPU（新的诊断）', '其他设备问题，改用 CPU']) {
    const english = cpu(original);
    assert.match(english, /Using the CPU.*Check the service logs/);
    assert.doesNotMatch(english, /新的诊断|其他设备问题|改用 CPU/);
    assert.ok(schedule({}, 'zh', true, 'ready', true, {
      hybridStatus: 'ready', embeddingDevice: 'CPU', embeddingReason: original,
    }).includes(original));
  }
  const waiting = '等待当前资料版本的索引就绪';
  const cutover = { hybridStatus: 'waiting', indexProgress: { done: 0, total: 0, reason: waiting } };
  const english = schedule({}, 'en', true, 'ready', true, cutover);
  assert.match(english, /Waiting for the current materials index to be ready/);
  assert.ok(!english.includes(waiting));
  assert.ok(schedule({}, 'zh', true, 'ready', true, cutover).includes(waiting));
  const failed = schedule({}, 'en', true, 'ready', true, {
    hybridStatus: 'unavailable', embeddingReason: '嵌入服务超时',
    indexProgress: {done: 0, total: 5, reason: '嵌入服务超时，稍后自动重试'},
  });
  assert.equal(failed.split('Embedding service timed out').length, 2);
  assert.match(failed, /Will retry automatically/);
  const retained = schedule({}, 'en', true, 'ready', true, {
    revision: 'current', hybridStatus: 'ready',
    knowledgeIndex: {revision: 'current', officialImageTotal: 5, officialImageDone: 2,
      reason: '嵌入服务未提供视觉能力，保留文字索引'},
  });
  assert.match(retained, /Official image index.*2 \/ 5.*text index is retained/s);
  assert.match(schedule({ purpose: 'public_review' }), /Public preview checks.*Paused.*1 \/ 3/s);
  assert.match(schedule({ purpose: 'public_review' }, 'zh'), /公开预览审核.*已暂停.*1 \/ 3/s);
  const text = { reasonCode: 'no_projection', unreleased: 0, reason: 'legacy reason' };
  assert.match(schedule(text, 'zh', true, 'unavailable'), /图片识别不可用，资料理解仅文字.*1 \/ 3.*未配置视觉投影/s);
  assert.match(schedule(text, 'en', true, 'unavailable'), /Image recognition unavailable\. Text analysis available.*visual projector/s);
  const lost = schedule({ reasonCode: 'unreleased', unreleased: 1, reason: 'legacy reason',
    parallelReason: 'legacy reason' }, 'en', true, 'unavailable');
  assert.match(lost, /Unavailable.*Automatic analysis is paused/s);
  const stopped = '无法确认后台推理槽归属或释放，自动识别已暂停。请停止服务后重新启动';
  const blocked = {reasonCode: 'unreleased', unreleased: 1, reason: stopped};
  assert.match(schedule(blocked, 'en', false, 'unavailable'), /Automatic analysis is paused.*Stop and restart the services/s);
  assert.ok(schedule(blocked, 'zh', false, 'unavailable').includes(stopped));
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
    automatic: 'automatically', failure_backoff: 'model failure', foreground_pressure: 'foreground demand',
    waiting_idle: 'idle period', release_slow: 'Reducing batch size', device_changed: 'changed GPU',
    foreground_suspended: 'foreground queue clears', joint_capacity: 'resources available to both models',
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
  const automatic = schedule({ calibration: 'missing', recalibrate: '' }, 'zh', true);
  assert.match(automatic, /从单路起步.*自动调整并发/);
  assert.doesNotMatch(automatic, /<code/);
  const main = { parallelForeground: 6, parallelForegroundWaiting: 3, parallelLimit: 6, parallelBudget: 0, parallelTarget: 0,
    parallelActive: 0, active: 4, parallelReasonCode: 'foreground_pressure' };
  const index = { hybridStatus: 'building', embeddingProgress: { parallelForeground: 2, parallelBudget: 6,
    parallelForegroundWaiting: 0, parallelTarget: 5, parallelActive: 3, parallelBatch: 5, parallelReasonCode: 'context_wait' } };
  const together = schedule(main, 'zh', true, 'paused', true, index);
  assert.match(together, /资料理解并发.*前台需求.*6.*前台等待.*3.*后台额度.*0.*当前目标.*0.*后台在途.*0.*前台需求调整/s);
  assert.match(together, /向量化并发.*前台需求.*2.*前台等待.*0.*后台额度.*6.*当前目标.*5.*后台在途.*3.*最近批次输入数.*5.*前台检索余量/s);
  assert.doesNotMatch(together, /后台在途[^0-9]+4/);
  const englishIndex = schedule({}, 'en', true, 'ready', true, index);
  assert.match(englishIndex, /Indexing concurrency.*Foreground demand.*2.*Last batch inputs.*5.*reserving space for search/s);
  assert.doesNotMatch(englishIndex, /Analysis concurrency/);
  assert.doesNotMatch(schedule({}, 'en', true, 'ready', true, {...index, hybridStatus: 'disabled'}), /Indexing concurrency/);
  const joint = (mode: string, reason: string, language = 'en', hybridStatus = 'building') =>
    schedule({}, language, true, 'ready', true, {hybridStatus, jointProgress: {mode, vision: 2, embedding: 0, reason}});
  assert.match(joint('rotation', 'resource'), /Model scheduling.*Alternating.*Reserved for analysis.*2.*Reserved for indexing.*0.*Insufficient shared resources/s);
  assert.match(joint('rotation', 'sampling', 'zh'), /双模型调度.*轮转.*主模型后台获配.*2.*嵌入模型后台获配.*0.*等待稳定采样/s);
  assert.match(joint('solo', 'exclusive'), /Single model.*Exclusive operation in progress/s);
  const held = joint('blocked', 'unreleased', 'zh');
  assert.match(held, /双模型调度.*两个模型均暂停新发后台任务.*等待核实槽位释放/s);
  assert.doesNotMatch(held, /轮转|主模型后台获配|嵌入模型后台获配/);
  for (const held of [joint('blocked', 'unreleased'), joint('blocked', ''), joint('rotation', 'unreleased')]) {
    assert.match(held, /New background tasks paused for both models.*until slot release is verified/s);
    assert.doesNotMatch(held, /Alternating|Reserved for analysis|Reserved for indexing/);
  }
  for (const [mode, width, label] of [['solo', 0, 'Idle'], ['shared', 1, 'Concurrent']] as const) {
    assert.ok(schedule({}, 'en', true, 'ready', true, {hybridStatus: 'building',
      jointProgress: {mode, vision: width, embedding: width}}).includes(label));
  }
  assert.doesNotMatch(joint('shared', '', 'en', 'disabled'), /Model scheduling/);
  assert.doesNotMatch(joint('unknown', 'sampling'), /Model scheduling/);
  for (const [parallelReasonCode, phrase] of [['telemetry_stale', 'fresh resource sample'], ['identity_lost', 'device changed']]) {
    const stalled = schedule({}, 'en', true, 'ready', true, { ...index,
      embeddingProgress: {parallelTarget: 0, parallelReasonCode} });
    assert.ok(stalled.includes(phrase) && !stalled.includes('Using one slot'));
  }
});

test('reasoning uses only verified native levels and explains pending and automatic modes', async context => {
  const vite = await adminServer(context);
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
  const defaults = field({ready: false, reason: '等待重新核验模型能力', notice: '已切换模型，推理强度恢复自动'});
  assert.match(defaults, /Model changed.*reset to Auto.*Waiting to recheck model capabilities/s);
  assert.doesNotMatch(defaults, /已切换|等待重新核验/);
  const paused = {ready: false, reason: '无法确认后台推理槽归属或释放，自动识别已暂停。请停止服务后重新启动'};
  assert.match(field(paused), /Automatic analysis is paused.*Stop and restart the services/s);
  assert.ok(!field(paused).includes(paused.reason) && field(paused, 'zh').includes(paused.reason));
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
  const vite = await adminServer(context);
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

test('queue identity errors keep the recovery instructions on both reads and writes', async context => {
  const vite = await adminServer(context);
  const { writeMaterial, readMaterial, libraryError } = await vite.ssrLoadModule('/src/materials.ts');
  const { ApiError } = await vite.ssrLoadModule('/src/api.ts');
  const signal = new AbortController().signal;
  let calls = 0;
  const fail = async () => {
    calls++;
    throw new ApiError(503, 'knowledge_queue_mismatch', '导入队列与当前资料库不匹配');
  };
  for (const op of [() => readMaterial(fail, 'status', signal), () => writeMaterial(fail, 'create', {}, signal)]) {
    await assert.rejects(op(), error => {
      const english = libraryError(error, (_: string, en: string) => en);
      assert.match(english, /import queue.*original library.*Do not delete/i);
      assert.doesNotMatch(english, /导入队列/);
      assert.match(libraryError(error, (zh: string) => zh), /导入队列.*停服.*不要删除/);
      return true;
    });
  }
  assert.equal(calls, 2);
});

test('task reports require the submitted ID and timeouts never replay an uncertain write', async context => {
  const vite = await adminServer(context);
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

test('website reviews split pending facts by verification before search and pagination', () => {
  const counts = { pending: 2, conflict: 1, deferred: 30, restricted: 5, automatic: 20 };
  assert.deepEqual(reviewTotals(counts), { pending: 3, deferred: 30, restricted: 5 });
  assert.deepEqual(reviewTotals(undefined), { pending: undefined, deferred: undefined, restricted: undefined });
  assert.deepEqual(reviewTotals({...counts, pending: 0, conflict: 0}), { pending: 0, deferred: 30, restricted: 5 });
  const base: Reviews['items'][number] = { id: 'verified', path: 'a', title: 'B', url: 'c', sha256: 'd', scope: 'Model',
    method: 'understanding', text: 'fact', status: 'pending', locator: 'A1', basis: '', condition: '短背板',
    proof: {kind: 'fact', index: 0, stage: 'verify', decision: 'uncertain', evidence: -1} };
  const missing = Array.from({length: 30}, (_, i) => ({...base, id: String(i), proof: undefined, locator: 'B' + i}));
  const grouped = groupReviews([...missing, base, {...base, id: 'legacy', method: 'vision'},
    {...base, id: 'manual', proof: {...base.proof!, stage: 'manual'}},
    {...base, id: 'approved', status: 'approved', proof: undefined},
    {...base, id: 'rejected', status: 'rejected', proof: undefined},
    {...base, id: 'revoked', status: 'revoked', proof: undefined}]);
  assert.deepEqual(grouped.pending, [base]);
  assert.equal(grouped.unverified.length, 32);
  assert.deepEqual(filterReviews(grouped.unverified, ' b29 '), [missing[29]]);
  assert.deepEqual(filterReviews(grouped.pending, 'b29'), []);
  assert.deepEqual(filterReviews(grouped.pending, '短背板'), [base]);
  assert.equal(canDecide(grouped.unverified, 'approve'), false);
  assert.equal(canDecide(grouped.unverified, 'reject'), true);
  assert.equal(canDecide(grouped.approved, 'revoke'), true);
  assert.equal(canDecide(grouped.approved, 'reject'), false);
  assert.equal(canDecide(grouped.rejected, 'approve'), false);
  assert.equal(canDecide(grouped.revoked, 'revoke'), false);
  const batch = Array.from({length: 50}, (_, i) => ({...base, id: 'v' + i}));
  assert.equal(canDecide(batch, 'approve'), true);
  assert.equal(canDecide([...batch, base], 'approve'), false);
  for (const extra of [base, missing[0], {...base, id: 'error', error: 'invalid'}, {...base, id: 'empty', text: ''}]) {
    assert.equal(canDecide([base, extra], 'approve'), false);
  }
});

test('the workbench distinguishes active and latest and never invents counts during loading', async context => {
  const vite = await adminServer(context);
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
  const counts = { pending: 20, conflict: 2, deferred: 30, restricted: 5, automatic: 20 };
  const html = render(MaterialWorkbench, { props: { t, active, latest, library: {items: [latest, active]},
    data: {reviewCounts: {pending: 100}}, revision: 0, reviewQueues: {official: counts} } }).body;
  assert.match(html, /Active version.*2026-12-25.*Newest version.*2026-12-26/s);
  assert.match(html, /Website decisions and conflicts.*22.*Import decisions and conflicts.*—.*Recent tasks/s);
  const queue = render(MaterialWorkbench, {props: {t, active, latest, library: {items: [latest, active]},
    data: {reviewCounts: {pending: 100, unverifiedCount: 30, cacheUnavailable: true, failed: 42}}, revision: 0,
    reviewQueues: {official: {...counts, pending: 0, conflict: 0}}}}).body;
  assert.match(queue, /data-review="pending".*Website decisions and conflicts.*>0<.*<details[^>]*class="other[^>]*>.*data-review="deferred".*Deferred website facts.*>30</s);
  assert.match(queue, /Website recognition cache unavailable/);
  assert.doesNotMatch(queue, /Flagged candidates/);
  assert.doesNotMatch(queue, /<details[^>]*open[^>]*>/);
  const item = {kind: 'fact', index: 1, row: 7, decision: 'supported', stage: 'verify', evidence: 0, withheld: true};
  const evidence = render(MaterialEvidence, { props: { t, onrevoke: () => {}, part: {proofs: [item],
    candidates: ['other', '<img>'], rows: [6, 7], actualByStage: {confirm: 'high'}, confirmReason: '初筛不确定'} } }).body;
  assert.match(evidence, /Empty result check.*high.*inconclusive.*Source row 7.*&lt;img.*Approval deferred/s);
  assert.match(evidence, /View candidates awaiting verification.*other/s);
  assert.doesNotMatch(evidence, /<img>|<button|Revoke approval|Approve and publish/);
  const { default: MaterialProcessing } = await vite.ssrLoadModule('/src/MaterialProcessing.svelte');
  const missing = {candidates: ['unsubmitted'], proofs: [], unreviewedText: [[1, 3]],
    text: '好<>', actualByStage: {understand: 'low'}};
  const processing = render(MaterialProcessing, {props: {t, item: {reasoningEffort: 'medium',
    fragments: [missing, {actualByStage: {understand: 'high'}}]}}}).body;
  assert.match(processing, /Unreviewed text.*Awaiting verification.*setting at publication.*medium.*Mixed.*low \/ high/s);
  for (const onrevoke of [undefined, () => {}]) {
    const gap = render(MaterialEvidence, {props: {t, onrevoke, part: missing}}).body;
    assert.match(gap, /cannot be approved directly.*Characters 2–3.*&lt;.*Awaiting verification.*1/s);
    assert.match(gap, onrevoke ? /Reanalyze/ : /Update now/);
    assert.doesNotMatch(gap, /Reject|<button/);
    assert.doesNotMatch(gap, /Approve and publish|Revoke approval|Fact verification/);
  }
});

test('the MCP workspace lists every instance in API order and renders editable or read-only details', async (context) => {
  const vite = await adminServer(context);
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: McpServers } = await vite.ssrLoadModule('/src/McpServers.svelte');
  const base: Service = {
    id: 'disabled', type: 'websearch', enabled: false, status: 'stopped',
    settings: { provider: 'auto' }, preferredPort: 31814, port: null, effectiveSettings: null, restarts: 0,
  };
  const services: Service[] = [
    base,
    { ...base, id: 'removed', configurationStatus: 'removed', status: 'running', port: 31900, restarts: 3, lastAction: 'restart', error: 'offline' },
    { ...base, id: 'pending', configurationStatus: 'pendingRestart' },
    { ...base, id: 'changed', configurationStatus: 'typeChanged', configuredType: 'materials' },
  ];
  function detail(selectedId: string | null, instances = services, language: 'zh' | 'en' = 'en', outdated = false): string {
    return render(McpServers, { props: {
      list: { services: instances, snapshotAt: 1234, materialsStatus: 'ok', revision: '1', configuredKeys: {},
        autoEngineCatalog: [], defaultAutoEngineOrder: [] },
      selectedId, busy: false, outdated,
      t: (zh: string, en: string) => language === 'zh' ? zh : en,
    } }).body;
  }

  const editable = detail('disabled');
  assert.deepEqual([...editable.matchAll(/id="mcp-instance-([^"]+)"/g)].map(match => match[1]),
    services.map(service => service.id));
  assert.match(editable, /1 \/ 4 running.*Materials lookup · Healthy/s);
  assert.match(editable, /Stopped · —.*Recovery attempts 0.*Running · 31900.*Recovery attempts 3/s);
  assert.match(editable, /Start.*Stop.*Restart.*Preferred port.*31814.*Starts on launch.*Disabled.*Last action.*Save and apply/s);
  assert.match(detail('removed'), /Last action.*Restart.*offline/s);
  const outdated = detail('removed', services, 'en', true);
  assert.match(outdated, /Materials lookup · Unknown/);
  assert.equal([...outdated.matchAll(/<button[^>]*disabled/g)].length, 3);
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
    assert.equal([...readonly.matchAll(/<button[^>]*disabled/g)].length, id === 'removed' ? 2 : 3);
  }
  assert.match(detail(null, []), /No MCP instances are available/);
});

test('a running backfill shows a localized progress update and keeps unknown diagnostics', async context => {
  const vite = await adminServer(context);
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: Jobs } = await vite.ssrLoadModule('/src/KnowledgeJobs.svelte');
  const job = { id: 'job', dataset: 'library', action: 'enrich', status: 'running', done: 1, total: 2 };
  const message = '已有有效理解，等待合并核对';
  const jobs = [{ ...job, message }, { ...job, id: 'failed', status: 'failed', message: 'Source <problem>' }];
  const show = (english: boolean) => render(Jobs, { props: {
    jobs, batches: [], t: (zh: string, en: string) => english ? en : zh,
  } }).body;
  const en = show(true);
  assert.match(en, /Job stage progress.*1 \/ 2.*Current analysis is valid.*Source &lt;problem(?:>|&gt;)/s);
  assert.doesNotMatch(en, /<problem>/);
  assert.ok(!en.includes(message));
  assert.ok(show(false).includes(message));
});
