import { afterEach, test } from 'node:test';
import assert from 'node:assert/strict';
import {
	finishTask, observeCompletion, openIntent, prepareTurn, restoreTask, startTask, taskHeaders, verifyEnd
} from './task-activity.ts';

const realFetch = globalThis.fetch;
const realStorage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');

afterEach(() => {
	globalThis.fetch = realFetch;
	if (realStorage) Object.defineProperty(globalThis, 'sessionStorage', realStorage);
	else delete globalThis.sessionStorage;
});

function browser() {
	const writes = [];
	const storage = new Map();
	Object.defineProperty(globalThis, 'sessionStorage', {
		configurable: true, value: {
			getItem: k => storage.get(k) ?? null,
			setItem: (k, v) => storage.set(k, v),
			removeItem: k => storage.delete(k)
		}
	});
	globalThis.fetch = async (url, init) => {
		assert.equal(init.method, 'POST');
		assert.ok(url.startsWith('/vastarmorai/tasks/'));
		writes.push([url.split('/').pop(), JSON.parse(init.body)]);
		return new Response(null, { status: 204 });
	};
	return writes;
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
	original.messageId = 'assistant';
	prepareTurn(original, 'same::model');
	assert.equal(restoreTask('same::model'), undefined);
	observeCompletion(original, 'server-generation');

	const restored = restoreTask('same::model');
	assert.equal(restored.messageId, 'assistant');
	assert.deepEqual(taskHeaders(restored), { 'X-Vastarmor-Task': original.token });
	observeCompletion(restored, 'a-different-generation');
	verifyEnd(restored, 'stop', false);
	assert.equal(restored.cleanStop, false);

	const matching = restoreTask('same::model');
	observeCompletion(matching, 'server-generation');
	verifyEnd(matching, 'stop', false);
	finishTask(matching, 'completed');
	assert.equal(events.at(-1)[1].state, 'completed');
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
	task.messageId = 'assistant';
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
