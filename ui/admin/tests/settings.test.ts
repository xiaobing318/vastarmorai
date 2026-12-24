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

test('analysis concurrency is optional, localized and read-only even before settings load', async context => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-schedule-'));
  let vite: Awaited<ReturnType<typeof createServer>> | undefined;
  context.after(async () => {
    try { await vite?.close(); }
    finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  vite = await createServer({ cacheDir, server: { middlewareMode: true, watch: null, hmr: false } });
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: MaterialSchedule } = await vite.ssrLoadModule('/src/MaterialSchedule.svelte');
  function schedule(fields: Record<string, unknown>, language = 'en') {
    return render(MaterialSchedule, { props: {
      t: (zh: string, en: string) => language === 'zh' ? zh : en,
      overview: { visionStatus: 'paused', visionProgress: { done: 1, total: 3, reason: 'Idle', ...fields } },
    } }).body;
  }
  const legacy = schedule({});
  assert.match(legacy, /Paused.*1 \/ 3.*Idle/s);
  assert.doesNotMatch(legacy, /Analysis concurrency|Recalibrate/);
  assert.match(schedule({ purpose: 'public_review' }), /Public preview checks.*Paused.*1 \/ 3/s);
  assert.match(schedule({ purpose: 'public_review' }, 'zh'), /公开预览审核.*已暂停.*1 \/ 3/s);
  for (const [calibration, label] of Object.entries({
    ready: 'Calibrated', missing: 'Not calibrated', invalid: 'Calibration invalid',
    unsupported: 'Calibration unsupported', testing: 'Testing concurrency', checking: 'Checking calibration',
  })) {
    const partial = schedule({ calibration, recalibrate: '  ', parallelReason: '  ' });
    assert.ok(partial.includes(label), calibration);
    assert.doesNotMatch(partial, /In flight|Concurrency limit|Current target|Waiting in this batch|Scheduling reason|<code/);
  }
  const full = schedule({ calibration: 'ready', parallelLimit: 4, parallelTarget: 2, active: 0, waiting: 3,
    parallelReason: 'Idle', recalibrate: 'vai --test <example>' }, 'zh');
  assert.match(full, /资料理解并发.*已校准.*并发上限.*4.*当前目标.*2.*在途.*0.*本批等待.*3/s);
  assert.equal(full.split('Idle').length, 2);
  assert.match(full, /<code[^>]*>vai --test &lt;example/);
  assert.doesNotMatch(full, /<example>|<input|<select/);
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
