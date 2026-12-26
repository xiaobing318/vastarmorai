// Installed only in the matched, gateway-served llama WebUI.
// Task capabilities and replay metadata stay in the submitting tab.
export type TaskState = 'completed' | 'cancelled' | 'failed' | 'incomplete';

export interface TaskTrace {
	id: string;
	token: string;
	startWall: number;
	startClock: number;
	messageId: string;
	streamId: string;
	turnId?: string;
	completionId: string;
	cleanStop: boolean;
	replaying: boolean;
	matched: boolean;
	closed: boolean;
	runId?: string;
	receipt?: string;
	convId?: string;
	interrupted?: boolean;
}

type Receipt = { id: string; runId: string; receipt: string };
type Binding = Receipt & { messageId: string; interrupted?: boolean };
export type FollowUp = { kind: 'steer' | 'queue'; task?: TaskTrace };
const prefix = 'vastarmorai.task.v1.';
const receiptKey = (convId: string) => 'vastarmorai.task-status.v1.' + convId;
const changeEvent = 'vastarmor-task-change';
const clock = () => performance.timeOrigin + performance.now();
const controllers = new WeakMap<TaskTrace, AbortController>();
const acceptedReplays = new WeakSet<TaskTrace>();

export function hasTaskReceipt(task?: TaskTrace): task is TaskTrace & Receipt {
	return !!task && typeof task.runId === 'string' && /^[0-9a-f]{32}$/.test(task.runId) &&
		typeof task.receipt === 'string' && /^[0-9a-f]{64}$/.test(task.receipt);
}

function readBinding(convId: string): Binding | undefined {
	try {
		const value = JSON.parse(localStorage.getItem(receiptKey(convId)) || 'null');
		if (value && typeof value.messageId === 'string' && typeof value.id === 'string' &&
			/^[0-9a-f]{32}$/.test(value.runId) && /^[0-9a-f]{64}$/.test(value.receipt)) return value;
	} catch { /* Local history is optional. */ }
}

function saveBinding(convId: string, binding?: Binding, announce = true) {
	try {
		if (binding) localStorage.setItem(receiptKey(convId), JSON.stringify(binding));
		else localStorage.removeItem(receiptKey(convId));
		if (announce) window.dispatchEvent(new Event(changeEvent));
	} catch { /* A private tab can still send this turn. */ }
}

export function taskRun(convId: string, messageId: string): string | undefined {
	const binding = readBinding(convId);
	return binding?.messageId === messageId ? binding.runId : undefined;
}

export function forgetTask(convId: string, deleted?: string[]) {
	const current = readBinding(convId);
	if (current && (!deleted || deleted.includes(current.messageId))) saveBinding(convId);
}

/** Keep the capability in this tab. A re-opened conversation can only verify its last answer. */
export function bindTask(task: TaskTrace | undefined, convId: string, messageId: string, controller: AbortController) {
	if (!task || task.closed) return;
	controllers.set(task, controller);
	task.convId = convId;
	task.messageId = messageId;
	if (task.runId && task.receipt) {
		saveBinding(convId, { id: task.id, runId: task.runId, receipt: task.receipt, messageId });
	}
}

async function statusOf({ id, runId, receipt }: Receipt) {
	try {
		const reply = await fetch('/vastarmorai/tasks/status', {
			method: 'POST', headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ id, runId, receipt }), signal: AbortSignal.timeout(1500), redirect: 'error'
		});
		if (reply.status === 404) return { state: 'missing', current: false };
		if (!reply.ok) return;
		const result = await reply.json();
		if (result.runId === runId && typeof result.current === 'boolean' && typeof result.state === 'string') {
			return { state: result.state as string, current: result.current as boolean };
		}
	} catch { /* Recheck the same receipt after reconnecting. */ }
}

export function watchTask(convId: string, messageId: string, display: (interrupted: boolean) => void) {
	let version = 0;
	let timer: ReturnType<typeof setTimeout> | undefined;
	const refresh = async () => {
		const request = ++version;
		clearTimeout(timer);
		const binding = readBinding(convId);
		if (!binding || binding.messageId !== messageId) {
			display(false);
			return;
		}
		display(!!binding.interrupted);
		const result = await statusOf(binding);
		if (request !== version || readBinding(convId)?.id !== binding.id) return;
		if (result && ['completed', 'cancelled'].includes(result.state)) {
			saveBinding(convId);
		} else if (result && ['incomplete', 'failed'].includes(result.state)) {
			heartbeats.get(binding.id)?.(true);
			display(true);
		} else if (result?.state !== 'missing') {
			timer = setTimeout(refresh, 15_000);
		}
	};
	const visible = () => { if (!document.hidden) void refresh(); };
	const shared = (event: StorageEvent) => { if (event.key === receiptKey(convId)) void refresh(); };
	window.addEventListener('storage', shared);
	window.addEventListener(changeEvent, refresh);
	window.addEventListener('online', refresh);
	document.addEventListener('visibilitychange', visible);
	void refresh();
	return () => {
		version++;
		clearTimeout(timer);
		window.removeEventListener('storage', shared);
		window.removeEventListener(changeEvent, refresh);
		window.removeEventListener('online', refresh);
		document.removeEventListener('visibilitychange', visible);
	};
}

async function post(
	event: string, fields: Record<string, string | number>, onReply?: (response: Response) => void
): Promise<boolean> {
	try {
		const response = await fetch('/vastarmorai/tasks/' + event, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(fields),
			signal: AbortSignal.timeout(1500),
			redirect: 'error'
		});
		onReply?.(response);
		return response.status === 204;
	} catch {
		// Chat still works when task measurement is unavailable.
		return false;
	}
}

// A tab waiting for tool approval is still active even between HTTP requests.
// The timer belongs to the tab and must never be serialized into a replay record.
const heartbeats = new Map<string, (interrupted?: boolean) => void>();

function track(task: TaskTrace, replay = false): TaskTrace {
	if (typeof document === 'undefined') return task;
	const { id, token } = task;
	heartbeats.get(id)?.();
	const beat = () => { void post('heartbeat', { id, token }, reply => {
		if (heartbeats.get(id) !== stop || task.closed) return;
		if (reply.status === 404) {
			stop();
			interruptTask(task);
		} else if (reply.status === 503) {
			void reply.json().then(body => {
				if (heartbeats.get(id) === stop && body.error === 'stopping') interruptTask(task);
			}).catch(() => {});
		}
	}); };
	const visible = () => { if (!document.hidden) beat(); };
	const timer = setInterval(beat, 30_000);
	function stop(interrupted = false) {
		clearInterval(timer);
		document.removeEventListener('visibilitychange', visible);
		if (heartbeats.get(id) === stop) heartbeats.delete(id);
		if (interrupted) interruptTask(task, 'confirmed');
	}
	heartbeats.set(id, stop);
	document.addEventListener('visibilitychange', visible);
	if (replay) beat();
	return task;
}

export async function startTask(onBlocked?: () => void): Promise<TaskTrace | undefined> {
	try {
		// getRandomValues also works on ordinary HTTP origins supported by the chat gateway.
		const bytes = crypto.getRandomValues(new Uint8Array(48));
		bytes[6] = (bytes[6] & 0x0f) | 0x40;
		bytes[8] = (bytes[8] & 0x3f) | 0x80;
		const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
		const id = [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16),
			hex.slice(16, 20), hex.slice(20, 32)].join('-');
		const token = hex.slice(32);
		const task: TaskTrace = {
			id, token, startWall: Date.now(), startClock: clock(),
			messageId: '', streamId: '', completionId: '', cleanStop: false,
			replaying: false, matched: false, closed: false
		};
		if (await post('start', { id: task.id, token }, response => {
			if (response.status === 503 && response.headers.has('X-Vastarmor-Gate')) onBlocked?.();
			task.runId = response.headers.get('X-Vastarmor-Run') || undefined;
			task.receipt = response.headers.get('X-Vastarmor-Receipt') || undefined;
		})) {
			if (hasTaskReceipt(task)) return track(task);
			// A stripped acknowledgement may still have created a real lease.
			finishTask(task, 'incomplete');
		}
	} catch {
		// Restricted browsing modes can disable crypto or storage.
	}
}

function save(task: TaskTrace): void {
	try {
		sessionStorage.setItem(prefix + task.streamId, JSON.stringify(task));
	} catch { /* An active task can finish without refresh support. */ }
}

/** Stop may arrive while the gateway is accepting this intent. Keep its original signal. */
export async function openIntent(signal: AbortSignal, followUp?: FollowUp) {
	const cancelled = { cancelled: true, task: undefined };
	if (signal.aborted) return cancelled;
	let expectedRun: string | undefined;
	if (followUp) {
		const previous = followUp.task;
		if (!hasTaskReceipt(previous) || previous.interrupted) return cancelled;
		if (followUp.kind === 'steer') {
			if (!(await currentTask(previous)) || signal.aborted) return cancelled;
			return { cancelled: false, task: previous };
		}
		// A separately queued question gets a fresh task. A restart may fall
		// between checking the previous receipt and registering its successor.
		if (followUp.kind !== 'queue' || !previous.closed) return cancelled;
		const status = await statusOf(previous);
		if (signal.aborted || !status?.current ||
			!['running', 'finishing', 'completed', 'cancelled'].includes(status.state)) return cancelled;
		expectedRun = previous.runId;
	}
	let blocked = false;
	const task = await startTask(() => { blocked = true; });
	if (blocked || signal.aborted || (expectedRun && task?.runId !== expectedRun)) {
		finishTask(task, 'cancelled');
		return cancelled;
	}
	return { cancelled: false, task };
}

/** A tool permission can outlive the server. Check again before executing the tool. */
export async function currentTask(task?: TaskTrace): Promise<boolean> {
	if (!hasTaskReceipt(task) || task.closed || task.interrupted) return false;
	const status = await statusOf(task);
	if (!task.closed && status?.current && status.state === 'running') return true;
	interruptTask(task, status ? 'expired' : 'unknown');
	return false;
}

function interruptTask(task: TaskTrace, reason: 'confirmed' | 'expired' | 'unknown' = 'expired') {
	if (task.closed) return;
	closeTask(task, 'incomplete', reason === 'unknown', reason !== 'confirmed');
	controllers.get(task)?.abort();
}

export function prepareTurn(task: TaskTrace | undefined, streamId: string): void {
	if (!task || task.closed) return;
	task.streamId = streamId;
	task.turnId = Array.from(crypto.getRandomValues(new Uint8Array(16)),
		byte => byte.toString(16).padStart(2, '0')).join('');
	task.completionId = '';
	task.matched = false;
	task.cleanStop = false;
	task.replaying = false;
	save(task);
}

function sameAnswer(task: TaskTrace) {
	const binding = task.convId ? readBinding(task.convId) : undefined;
	return binding && !binding.interrupted && binding.messageId === task.messageId &&
		binding.id === task.id && binding.runId === task.runId && binding.receipt === task.receipt;
}

export function restoreTask(streamId: string): TaskTrace | undefined {
	try {
		const raw = sessionStorage.getItem(prefix + streamId);
		if (!raw) return;
		const task: TaskTrace = JSON.parse(raw);
		if (!hasTaskReceipt(task) || task.closed || task.interrupted ||
			task.streamId !== streamId || !task.messageId || typeof task.completionId !== 'string' ||
			!task.turnId || !/^[0-9a-f]{32}$/.test(task.turnId) || !sameAnswer(task) ||
			!/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(task.id) ||
			!/^[0-9a-f]{64}$/.test(task.token) ||
			!Number.isFinite(task.startWall) || !Number.isFinite(task.startClock)) return;
		return { ...task, replaying: true, matched: false, cleanStop: false };
	} catch { return; }
}

/** Only the gateway can confirm that this replay still belongs to the accepted POST. */
export function beginReplay(task: TaskTrace, response: Response, controller: AbortController) {
	if (!task.replaying || task.closed || controller.signal.aborted || response.status !== 200 ||
		!task.turnId || response.headers.get('X-Vastarmor-Turn') !== task.turnId ||
		restoreTask(task.streamId)?.turnId !== task.turnId) return false;
	controllers.set(task, controller);
	acceptedReplays.add(task);
	track(task, true);
	return true;
}

export function taskHeaders(task?: TaskTrace): Record<string, string> {
	if (!task || task.closed) return {};
	const headers: Record<string, string> = { 'X-Vastarmor-Task': task.token };
	if (task.turnId) headers['X-Vastarmor-Turn'] = task.turnId;
	return headers;
}

export function observeCompletion(task: TaskTrace | undefined, id: string): boolean {
	if (!task) return true;
	if (task.closed || typeof id !== 'string' || !id) return false;
	if (task.replaying && (!acceptedReplays.has(task) || !sameAnswer(task))) return false;
	if (!task.completionId) {
		task.completionId = id;
		save(task);
	}
	task.matched = task.completionId === id;
	return task.matched;
}

export function verifyEnd(task: TaskTrace | undefined, reason: string | undefined, hasTools: boolean): void {
	if (task) task.cleanStop = task.matched && reason === 'stop' && !hasTools;
}

export function finishTask(task: TaskTrace | undefined, state: TaskState): void {
	closeTask(task, state, true, true);
}

function closeTask(task: TaskTrace | undefined, state: TaskState, send: boolean, announce: boolean) {
	if (!task || task.closed) return;
	task.closed = true;
	heartbeats.get(task.id)?.();
	let elapsedMs = Math.round(clock() - task.startClock);
	const wallMs = Date.now() - task.startWall;
	if (!Number.isSafeInteger(elapsedMs) || elapsedMs < 0 || Math.abs(elapsedMs - wallMs) > 5000) {
		state = 'incomplete';
		elapsedMs = 0;
	} else if (state === 'completed' && !task.cleanStop) {
		state = 'incomplete';
	}
	task.interrupted = state === 'incomplete' || state === 'failed';
	try {
		const key = prefix + task.streamId;
		const saved = sessionStorage.getItem(key);
		if (saved && JSON.parse(saved).id === task.id) sessionStorage.removeItem(key);
	} catch { /* Storage is optional. */ }
	if (task.convId) {
		const binding = readBinding(task.convId);
		if (binding?.id === task.id) {
			saveBinding(task.convId, { ...binding, interrupted: task.interrupted }, announce);
		}
	}
	if (!send) return;
	const fields = { id: task.id, token: task.token, state, elapsedMs };
	void post('finish', fields).then(async ok => {
		if (!ok) await post('finish', fields);
		if (typeof window !== 'undefined') window.dispatchEvent(new Event(changeEvent));
	});
}
