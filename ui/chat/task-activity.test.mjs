import { afterEach, test } from 'node:test';
import assert from 'node:assert/strict';
import {
	beginReplay, bindTask, currentTask, finishTask, forgetTask, observeCompletion, openIntent, prepareTurn,
	restoreTask, startTask, taskHeaders, taskRun, verifyEnd, watchTask
} from './task-activity.ts';

const realFetch = globalThis.fetch;
const realStorage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
const realLocal = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
const dispose = [];

afterEach(() => {
	while (dispose.length) dispose.pop()();
	globalThis.fetch = realFetch;
	if (realStorage) Object.defineProperty(globalThis, 'sessionStorage', realStorage);
	else delete globalThis.sessionStorage;
	if (realLocal) Object.defineProperty(globalThis, 'localStorage', realLocal);
	else delete globalThis.localStorage;
	delete globalThis.window;
	delete globalThis.document;
});

function browser() {
	const writes = [];
	for (const name of ['localStorage', 'sessionStorage']) {
		const storage = new Map();
		Object.defineProperty(globalThis, name, {
			configurable: true, value: {
				getItem: k => storage.get(k) ?? null,
				setItem: (k, v) => storage.set(k, v),
				removeItem: k => storage.delete(k)
			}
		});
	}
	globalThis.fetch = async (url, init) => {
		assert.equal(init.method, 'POST');
		assert.ok(url.startsWith('/vastarmorai/tasks/'));
		writes.push([url.split('/').pop(), JSON.parse(init.body)]);
		return new Response(null, { status: 204, headers: {
			'X-Vastarmor-Run': 'a'.repeat(32), 'X-Vastarmor-Receipt': 'b'.repeat(64)
		}});
	};
	return writes;
}

function attach(task, turn = task.turnId) {
	return beginReplay(task, new Response(null, { headers: { 'X-Vastarmor-Turn': turn } }),
		new AbortController());
}

test('one user intent covers every model and tool turn, later submissions use a new capability', async () => {
	const events = browser();
	const first = await startTask();
	first.messageId = 'assistant-1';
	prepareTurn(first, 'same-conversation::model');
	observeCompletion(first, 'generation-1');
	verifyEnd(first, 'tool_calls', true);
	assert.equal(first.cleanStop, false);
	assert.equal(events.length, 1);

	first.messageId = 'assistant-2';
	prepareTurn(first, 'same-conversation::model');
	observeCompletion(first, 'generation-2');
	verifyEnd(first, 'stop', false);
	finishTask(first, 'completed');
	finishTask(first, 'failed');
	const next = await startTask();
	assert.notEqual(first.id, next.id);
	assert.notEqual(first.token, next.token);
	assert.deepEqual(events.map(([name]) => name), ['start', 'finish', 'start']);
	assert.equal(events[1][1].state, 'completed');
	assert.equal(events[1][1].token, first.token);
	assert.equal(restoreTask('same-conversation::model'), undefined);
});

test('replayed finish requires the stored assistant and matching server generation', async () => {
	const events = browser();
	const original = await startTask();
	bindTask(original, 'same', 'assistant', new AbortController());
	prepareTurn(original, 'same::model');
	observeCompletion(original, 'server-generation');

	const restored = restoreTask('same::model');
	assert.equal(restored.messageId, 'assistant');
	assert.deepEqual(taskHeaders(restored), {
		'X-Vastarmor-Task': original.token, 'X-Vastarmor-Turn': original.turnId
	});
	assert.equal(attach(restored), true);
	assert.equal(observeCompletion(restored, 'a-different-generation'), false);
	verifyEnd(restored, 'stop', false);
	assert.equal(restored.cleanStop, false);

	const matching = restoreTask('same::model');
	assert.equal(attach(matching), true);
	observeCompletion(matching, 'server-generation');
	verifyEnd(matching, 'stop', false);
	finishTask(matching, 'completed');
	assert.equal(events.at(-1)[1].state, 'completed');
});

test('a reload during prefill can take the first generation id only on the accepted turn', async t => {
	browser();
	const { requests } = history(t);
	const task = await startTask();
	bindTask(task, 'same', 'assistant', new AbortController());
	prepareTurn(task, 'same::model');
	const first = restoreTask('same::model');
	assert.equal(first.completionId, '');
	assert.equal(observeCompletion(first, 'unconfirmed'), false);
	assert.equal(first.completionId, '');
	prepareTurn(task, 'same::model');
	const second = restoreTask('same::model');
	assert.notEqual(first.turnId, second.turnId);
	assert.equal(attach(first), false);
	assert.equal(attach(second, first.turnId), false);
	assert.deepEqual(requests.map(([op]) => op), ['start']);
	assert.equal(await currentTask(second), true);
	assert.equal(attach(second), true);
	assert.equal(observeCompletion(second, 'confirmed'), true);
	assert.equal(restoreTask('same::model').completionId, 'confirmed');
	assert.equal(observeCompletion(second, 'other'), false);
	assert.equal(restoreTask('same::model').completionId, 'confirmed');
	finishTask(second, 'incomplete');
	assert.deepEqual(requests.map(([op]) => op), ['start', 'status', 'heartbeat', 'finish']);
});

test('a missing turn, changed answer or replaced receipt cannot claim an unnumbered generation', async () => {
	browser();
	const task = await startTask();
	bindTask(task, 'same', 'original', new AbortController());
	prepareTurn(task, 'same');
	for (const fields of [{ turnId: undefined }, { messageId: 'other' }, { receipt: 'f'.repeat(64) }]) {
		sessionStorage.setItem('vastarmorai.task.v1.same', JSON.stringify({ ...task, ...fields }));
		assert.equal(restoreTask('same'), undefined);
	}
	prepareTurn(task, 'same');
	const pending = restoreTask('same');
	bindTask(task, 'same', 'new-answer', new AbortController());
	assert.equal(attach(pending), false);
	assert.equal(restoreTask('same'), undefined);
});

test('incomplete or truncated generations and clock discontinuities never become completed tasks', async () => {
	const events = browser();
	for (const [reason, tools, wallJump] of [['length', false, 0], ['stop', true, 0], ['stop', false, 3600000]]) {
		const task = await startTask();
		task.messageId = 'assistant';
		prepareTurn(task, 'conversation');
		observeCompletion(task, 'generation');
		verifyEnd(task, reason, tools);
		task.startWall -= wallJump;
		finishTask(task, 'completed');
		assert.equal(events.at(-1)[1].state, 'incomplete');
	}
});

test('explicit stops and failures stay terminal, and untracked requests have no task header', async () => {
	const events = browser();
	for (const state of ['cancelled', 'failed']) {
		const task = await startTask();
		finishTask(task, state);
		verifyEnd(task, 'stop', false);
		finishTask(task, 'completed');
		assert.equal(events.at(-1)[1].state, state);
		assert.deepEqual(taskHeaders(task), {});
	}
	assert.deepEqual(taskHeaders(undefined), {});
	globalThis.fetch = async () => { throw new Error('offline'); };
	assert.equal(await startTask(), undefined);
});

test('original HTTP chat origins can start tasks without the secure-context randomUUID API', async () => {
	browser();
	const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
	const getRandomValues = crypto.getRandomValues.bind(crypto);
	Object.defineProperty(globalThis, 'crypto', { configurable: true, value: { getRandomValues } });
	try {
		const task = await startTask();
		assert.match(task.id, /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
		assert.match(task.token, /^[0-9a-f]{64}$/);
	} finally {
		Object.defineProperty(globalThis, 'crypto', descriptor);
	}
});

test('stopping while a start is in flight cancels the original intent', async () => {
	const events = browser();
	const send = globalThis.fetch;
	const ack = Promise.withResolvers();
	globalThis.fetch = async (url, init) => {
		if (url.endsWith('/start')) await ack.promise;
		return send(url, init);
	};
	const controller = new AbortController();
	const opening = openIntent(controller.signal);
	controller.abort();
	ack.resolve();
	assert.deepEqual(await opening, { cancelled: true, task: undefined });
	assert.deepEqual(events.map(([event]) => event), ['start', 'finish']);
	assert.equal(events[1][1].state, 'cancelled');
});


test('a live approval renews its task and a restored or finished task leaves no stale timer', async t => {
	const events = browser();
	const page = new EventTarget();
	const timers = new Set();
	globalThis.document = page;
	t.after(() => { delete globalThis.document; });
	t.mock.method(globalThis, 'setInterval', (callback, delay) => {
		assert.equal(delay, 30_000);
		timers.add(callback);
		return callback;
	});
	t.mock.method(globalThis, 'clearInterval', callback => timers.delete(callback));
	const task = await startTask();
	bindTask(task, 'approval', 'assistant', new AbortController());
	prepareTurn(task, 'approval');
	observeCompletion(task, 'model-turn');
	for (const tick of timers) tick();
	assert.deepEqual(events.at(-1), ['heartbeat', { id: task.id, token: task.token }]);
	page.hidden = true;
	page.dispatchEvent(new Event('visibilitychange'));
	assert.equal(events.length, 2);
	page.hidden = false;
	page.dispatchEvent(new Event('visibilitychange'));
	const restored = restoreTask('approval');
	assert.equal(events.length, 3);
	assert.equal(attach(restored), true);
	assert.equal(timers.size, 1);
	assert.equal(events.length, 4);
	finishTask(restored, 'cancelled');
	page.dispatchEvent(new Event('visibilitychange'));
	assert.equal(timers.size, 0);
	assert.equal(events.length, 5);
	assert.equal(events.at(-1)[0], 'finish');
	const retired = await startTask();
	globalThis.fetch = async () => new Response(null, { status: 404 });
	for (const tick of timers) tick();
	await Promise.resolve();
	assert.equal(timers.size, 0);
	finishTask(retired, 'incomplete');
});

function history(t) {
	t.mock.method(globalThis, 'setInterval', () => 0);
	const storage = new Map();
	const requests = [];
	Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
		getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value),
		removeItem: key => storage.delete(key)
	} });
	globalThis.window = new EventTarget();
	globalThis.document = new EventTarget();
	const runId = 'a'.repeat(32);
	const receipt = 'b'.repeat(64);
	const result = { state: 'running', current: true, runId };
	globalThis.fetch = async (url, init) => {
		const op = url.split('/').pop();
		requests.push([op, JSON.parse(init.body)]);
		if (op === 'status') return Response.json(result);
		return new Response(null, { status: 204, headers: {
			'X-Vastarmor-Run': runId, 'X-Vastarmor-Receipt': receipt
		}});
	};
	return { result, storage, requests, runId, receipt };
}

test('a stale tool approval cannot start a new intent or execute after a service restart', async t => {
	const { result, requests, runId, receipt, storage } = history(t);
	const controller = new AbortController();
	const task = await startTask();
	dispose.push(() => finishTask(task, 'cancelled'));
	bindTask(task, 'c1', 'm1', controller);
	assert.equal(await currentTask(task), true);
	assert.equal(storage.size, 1);
	assert.ok(!Array.from(storage.values())[0].includes(task.token));
	Object.assign(result, { current: false, state: 'incomplete' });
	assert.equal(await currentTask(task), false);
	assert.ok(controller.signal.aborted && task.interrupted && task.closed);
	const next = await openIntent(new AbortController().signal, { kind: 'steer', task });
	assert.equal(next.cancelled, true);
	assert.deepEqual(requests.map(([op]) => op), ['start', 'status', 'status']);
	assert.deepEqual(requests.at(-1)[1], { id: task.id, runId, receipt });
});

test('the exact saved answer shows interruption on reload and honours a completed receipt', async t => {
	const { result, storage, requests } = history(t);
	const task = await startTask();
	dispose.push(() => finishTask(task, 'cancelled'));
	bindTask(task, 'c1', 'm1', new AbortController());
	assert.equal(taskRun('c1', 'm1'), task.runId);
	assert.equal(taskRun('c1', 'm2'), undefined);
	Object.assign(result, { current: false, state: 'incomplete' });
	const shown = [];
	const hide = watchTask('c1', 'm1', value => shown.push(value));
	dispose.push(hide);
	await new Promise(resolve => setImmediate(resolve));
	assert.equal(shown.at(-1), true);
	assert.deepEqual(requests.map(([op]) => op), ['start', 'status']);
	forgetTask('c1', ['another']);
	assert.equal(storage.size, 1);
	Object.assign(result, { state: 'completed' });
	window.dispatchEvent(new Event('online'));
	await new Promise(resolve => setImmediate(resolve));
	assert.equal(shown.at(-1), false);
	assert.equal(storage.size, 0);
});

test('a verified interrupted receipt also dismisses an outstanding tool approval', async t => {
	const { result, requests } = history(t);
	const task = await startTask();
	const controller = new AbortController();
	dispose.push(() => finishTask(task, 'cancelled'));
	bindTask(task, 'c1', 'first-turn', controller);
	bindTask(task, 'c1', 'second-turn', controller);
	Object.assign(result, { current: false, state: 'incomplete' });
	const shown = [];
	dispose.push(watchTask('c1', 'second-turn', value => shown.push(value)));
	await new Promise(resolve => setImmediate(resolve));
	assert.equal(shown.at(-1), true);
	assert.ok(controller.signal.aborted && task.interrupted);
	assert.ok(requests.every(([op]) => op === 'start' || op === 'status'));
});

test('an unconfirmed permission cannot dispatch and ends its original lease as incomplete', async t => {
	const { requests } = history(t);
	const task = await startTask();
	const controller = new AbortController();
	dispose.push(() => finishTask(task, 'cancelled'));
	bindTask(task, 'c1', 'm1', controller);
	const send = globalThis.fetch;
	globalThis.fetch = (url, init) => url.endsWith('/status') ? Promise.reject(new Error('offline')) : send(url, init);
	assert.equal(await currentTask(task), false);
	assert.equal(controller.signal.aborted, true);
	assert.deepEqual(requests.map(([name, body]) => [name, body.state]), [['start', undefined], ['finish', 'incomplete']]);
});

test('a late status response cannot overwrite the next answer in the same conversation', async t => {
	const { storage } = history(t);
	const first = await startTask();
	const second = await startTask();
	dispose.push(() => { finishTask(first, 'cancelled'); finishTask(second, 'cancelled'); });
	bindTask(first, 'c1', 'm1', new AbortController());
	const pending = Promise.withResolvers();
	const old = globalThis.fetch;
	globalThis.fetch = () => pending.promise;
	const shown = [];
	const hide = watchTask('c1', 'm1', value => shown.push(value));
	dispose.push(hide);
	bindTask(second, 'c1', 'm2', new AbortController());
	pending.resolve(Response.json({ runId: first.runId, current: false, state: 'completed' }));
	await new Promise(resolve => setImmediate(resolve));
	assert.equal(JSON.parse(Array.from(storage.values())[0]).id, second.id);
	assert.equal(shown.at(-1), false);
	globalThis.fetch = old;
	forgetTask('c1', ['m2']);
	assert.equal(storage.size, 0);
});

test('a rejected start never falls through to untracked inference', async () => {
	globalThis.fetch = async () => new Response(null, { status: 503, headers: { 'X-Vastarmor-Gate': 'stopping' } });
	assert.deepEqual(await openIntent(new AbortController().signal), { cancelled: true, task: undefined });
});

for (const failure of ['timeout', 429, 503, 'missing', 'malformed']) {
	test(`registration ${failure} allows a plain turn only, never approval or automatic follow-up`, async () => {
		const requests = [];
		const signal = new AbortController().signal;
		globalThis.fetch = async url => {
			const op = url.split('/').pop();
			requests.push(op);
			if (op === 'finish') return new Response(null, { status: 204 });
			if (failure === 'timeout') throw new DOMException('Timed out', 'TimeoutError');
			if (typeof failure === 'number') return new Response(null, { status: failure });
			const headers = { 'X-Vastarmor-Run': 'a'.repeat(32) };
			if (failure === 'malformed') headers['X-Vastarmor-Receipt'] = 'bad';
			return new Response(null, { status: 204, headers });
		};
		const plain = await openIntent(signal);
		assert.deepEqual(plain, { cancelled: false, task: undefined });
		assert.equal(await currentTask(plain.task), false);
		for (const kind of ['steer', 'queue']) {
			assert.deepEqual(await openIntent(signal, { kind, task: plain.task }), { cancelled: true, task: undefined });
		}
		assert.equal(requests.filter(op => op === 'start').length, 1);
		assert.ok(requests.every(op => op === 'start' || op === 'finish'));
	});
}

test('a stored task without its run or receipt cannot resume, renew or execute tools', async () => {
	const requests = browser();
	const task = await startTask();
	bindTask(task, 'chat', 'answer', new AbortController());
	prepareTurn(task, 'chat');
	observeCompletion(task, 'generation');
	for (const key of ['runId', 'receipt']) {
		const broken = { ...task, [key]: undefined };
		sessionStorage.setItem('vastarmorai.task.v1.chat', JSON.stringify(broken));
		assert.equal(restoreTask('chat'), undefined);
		assert.equal(await currentTask(broken), false);
	}
	assert.deepEqual(requests.map(([op]) => op), ['start']);
});

test('steering needs a current running task and keeps its original token', async t => {
	const { result, requests } = history(t);
	const signal = new AbortController().signal;
	const task = await startTask();
	dispose.push(() => finishTask(task, 'cancelled'));
	const steering = { kind: 'steer', task };
	assert.deepEqual(await openIntent(signal, steering), { cancelled: false, task });
	result.state = 'completed';
	assert.deepEqual(await openIntent(signal, steering), { cancelled: true, task: undefined });
	assert.deepEqual(requests.map(([op]) => op), ['start', 'status', 'status']);
});

for (const phase of ['same', 'before-check', 'before-start', 'unavailable']) {
	test(`queued message requires both registrations in the same run (${phase})`, async t => {
		const { result, requests } = history(t);
		const signal = new AbortController().signal;
		const task = await startTask();
		finishTask(task, 'cancelled');
		result.state = 'cancelled';
		if (phase === 'before-check') result.current = false;
		const send = globalThis.fetch;
		globalThis.fetch = async (url, init) => {
			const reply = await send(url, init);
			if (url.endsWith('/start')) {
				if (phase === 'before-start') reply.headers.set('X-Vastarmor-Run', 'c'.repeat(32));
				if (phase === 'unavailable') return new Response(null, { status: 503 });
			}
			return reply;
		};
		const next = await openIntent(signal, { kind: 'queue', task });
		dispose.push(() => finishTask(next.task, 'cancelled'));
		assert.equal(next.cancelled, phase !== 'same');
		if (phase === 'same') {
			assert.equal(next.task.runId, task.runId);
			assert.notEqual(next.task.id, task.id);
		} else assert.equal(next.task, undefined);
		const expected = ['start', 'finish', 'status'];
		if (phase !== 'before-check') expected.push('start');
		if (phase === 'before-start') expected.push('finish');
		assert.deepEqual(requests.map(([op]) => op), expected);
	});
}
