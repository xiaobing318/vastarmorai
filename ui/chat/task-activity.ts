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
	completionId: string;
	cleanStop: boolean;
	replaying: boolean;
	matched: boolean;
	closed: boolean;
}

const prefix = 'vastarmorai.task.v1.';
const clock = () => performance.timeOrigin + performance.now();

async function post(
	event: string, fields: Record<string, string | number>, onMissing?: () => void
): Promise<boolean> {
	try {
		const response = await fetch('/vastarmorai/tasks/' + event, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(fields),
			signal: AbortSignal.timeout(1500),
			redirect: 'error'
		});
		if (response.status === 404) onMissing?.();
		return response.status === 204;
	} catch {
		// Chat still works when task measurement is unavailable.
		return false;
	}
}

// A tab waiting for tool approval is still active even between HTTP requests.
// The timer belongs to the tab and must never be serialized into a replay record.
const heartbeats = new Map<string, () => void>();

function track(task: TaskTrace, replay = false): TaskTrace {
	if (typeof document === 'undefined') return task;
	const { id, token } = task;
	heartbeats.get(id)?.();
	const beat = () => { void post('heartbeat', { id, token }, stop); };
	const visible = () => { if (!document.hidden) beat(); };
	const timer = setInterval(beat, 30_000);
	function stop() {
		clearInterval(timer);
		document.removeEventListener('visibilitychange', visible);
		if (heartbeats.get(id) === stop) heartbeats.delete(id);
	}
	heartbeats.set(id, stop);
	document.addEventListener('visibilitychange', visible);
	if (replay) beat();
	return task;
}

export async function startTask(): Promise<TaskTrace | undefined> {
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
		if (await post('start', { id: task.id, token })) return track(task);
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
export async function openIntent(signal: AbortSignal, continued?: TaskTrace) {
	const task = continued && !continued.closed ? continued : await startTask();
	if (signal.aborted) {
		finishTask(task, 'cancelled');
		return { cancelled: true, task: undefined };
	}
	return { cancelled: false, task };
}

export function prepareTurn(task: TaskTrace | undefined, streamId: string): void {
	if (!task || task.closed) return;
	task.streamId = streamId;
	task.completionId = '';
	task.matched = false;
	task.cleanStop = false;
	save(task);
}

export function restoreTask(streamId: string): TaskTrace | undefined {
	try {
		const raw = sessionStorage.getItem(prefix + streamId);
		if (!raw) return;
		const task: TaskTrace = JSON.parse(raw);
		if (task.closed || task.streamId !== streamId || !task.messageId || !task.completionId ||
			!/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(task.id) ||
			!/^[0-9a-f]{64}$/.test(task.token) ||
			!Number.isFinite(task.startWall) || !Number.isFinite(task.startClock)) return;
		return track({ ...task, replaying: true, matched: false, cleanStop: false }, true);
	} catch { return; }
}

export function taskHeaders(task?: TaskTrace): Record<string, string> {
	return task && !task.closed ? { 'X-Vastarmor-Task': task.token } : {};
}

export function observeCompletion(task: TaskTrace | undefined, id: string): void {
	if (!task || task.closed || !id) return;
	if (!task.replaying) {
		task.completionId = id;
		save(task);
	}
	task.matched = task.completionId === id;
}

export function verifyEnd(task: TaskTrace | undefined, reason: string | undefined, hasTools: boolean): void {
	if (task) task.cleanStop = task.matched && reason === 'stop' && !hasTools;
}

export function finishTask(task: TaskTrace | undefined, state: TaskState): void {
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
	try {
		const key = prefix + task.streamId;
		const saved = sessionStorage.getItem(key);
		if (saved && JSON.parse(saved).id === task.id) sessionStorage.removeItem(key);
	} catch { /* Storage is optional. */ }
	const fields = { id: task.id, token: task.token, state, elapsedMs };
	void post('finish', fields).then(ok => { if (!ok) void post('finish', fields); });
}
