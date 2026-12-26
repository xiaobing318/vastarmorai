/** Write-only, pre-archive stream from an actual WebUI message. Offsets are JS UTF‑16 units. */
import type { DatabaseMessage } from '$lib/types/database';
import { archiveRequest, ArchiveHttpError } from './session-archive-wire';
import { taskRun } from './vastarmor-task';

export interface LiveContext {
	source: string;
	epoch: number;
	title?: string;
	toolOwner?: string;
	toolCallIndex?: number;
	stillOwner?: () => Promise<boolean>;
}

interface Acknowledgement {
	archiveId: string;
	run: string;
	seq: number;
	contentLength: number;
	reasoningLength: number;
	toolLength: number;
	resetRequired: boolean;
	superseded: boolean;
	archived?: boolean;
	publishedSha?: string;
}

interface Fields {
	content: string;
	reasoningContent: string;
	toolCalls: string;
}

const batchInterval = 50;
const heartbeatInterval = 2500;
const pageUnits = 8192;
type Frame = Record<string, unknown> & { op: string; seq: number };
type Scope = () => Promise<LiveContext>;

export function liveWriter(
	row: DatabaseMessage, generation: number, context: Scope, current = true,
	replay = false, onClose?: (confirmed: boolean) => void, onPublished?: (sha: string, epoch: number) => void
) {
	const { convId, id: messageId, role, type, timestamp, parent, model, toolCallId } = row;
	const node = { id: messageId, parent, role, type, timestamp, model, toolCallId };
	let fields: Fields = {
		content: row.content || '', reasoningContent: row.reasoningContent || '', toolCalls: row.toolCalls || ''
	};
	let scope: LiveContext | undefined;
	let archiveId: string | undefined;
	let run = taskRun(convId, messageId);
	let seq = 0, contentOffset = 0, reasoningOffset = 0, sentTools = '';
	let toolLength = 0;
	type Watermarks = { content: number; reasoning: number; tools: number };
	let replayFloor: Watermarks | undefined = replay ? { content: 0, reasoning: 0, tools: 0 } : undefined;
	let replaySeen: Watermarks | undefined;
	let started = false, stopped = false, busy = false, detached = false, sentDetached = false;
	let restoreOnStart = false;
	let needSnapshot = false;
	let previewGap = false, sentGap = false;
	let onDetach: (() => void) | undefined;
	let finalSha = '', sentFinal = '';
	let checkedPublication = '';
	let reset: { fields: Fields; content: number; reasoning: number; first: boolean } | undefined;
	let packet: Frame | undefined;
	let timer: ReturnType<typeof setTimeout> | undefined, due = Infinity;
	let retry = 150, retryAt = 0, lastChange = 0, firstBody = true;

	function stop(confirmed = false) {
		if (stopped) return;
		stopped = true;
		clearTimeout(timer);
		timer = undefined;
		packet = undefined;
		reset = undefined;
		onClose?.(confirmed);
	}

	function schedule(delay: number) {
		if (stopped || busy) return;
		const timestamp = Date.now();
		const next = Math.max(timestamp + delay, retryAt);
		if (timer !== undefined && next >= due) return;
		clearTimeout(timer);
		due = next;
		timer = setTimeout(() => {
			timer = undefined;
			due = Infinity;
			void send();
		}, Math.max(0, next - timestamp));
	}

	function dataFrame(value: Fields, contentAt: number, reasoningAt: number, isReset: boolean): Frame {
		const content = value.content.slice(contentAt, contentAt + pageUnits);
		const reasoning = value.reasoningContent.slice(reasoningAt, reasoningAt + pageUnits - content.length);
		const complete = contentAt + content.length >= value.content.length &&
			reasoningAt + reasoning.length >= value.reasoningContent.length;
		const frame: Frame = { op: isReset ? 'reset' : 'patch', seq: seq + 1 };
		if (content) Object.assign(frame, { contentOffset: contentAt, content });
		if (reasoning) Object.assign(frame, { reasoningOffset: reasoningAt, reasoningContent: reasoning });
		if (isReset) {
			if (reset?.first) frame.resetStart = true;
			if (complete) Object.assign(frame, { resetEnd: true, toolCalls: value.toolCalls });
		} else if (toolsChanged()) {
			frame.toolCalls = value.toolCalls;
		}
		return frame;
	}

	function bodyReady() {
		// A replay starts at byte zero. Even if it takes over the former connection,
		// only the part beyond that writer's acknowledged prefix is eligible.
		return fields.content.length >= contentOffset && fields.reasoningContent.length >= reasoningOffset;
	}

	function toolsChanged() {
		return fields.toolCalls !== sentTools && (!replayFloor || fields.toolCalls.length >= replayFloor.tools);
	}

	function releaseReplay() {
		if (started && replaySeen && replayFloor && replaySeen.content >= replayFloor.content &&
			replaySeen.reasoning >= replayFloor.reasoning && replaySeen.tools >= replayFloor.tools) {
			replayFloor = undefined;
			replaySeen = undefined;
		}
	}

	function nextFrame(): Frame {
		if (!started) return { op: 'start', seq: 0,
			node: { ...node, toolOwner: scope?.toolOwner, toolCallIndex: scope?.toolCallIndex },
			title: scope?.title, current };
		if (previewGap && !sentGap) return { op: 'gap', seq: seq + 1 };
		if (!previewGap && needSnapshot && !reset) {
			if (!bodyReady() || (replayFloor && fields.toolCalls.length < replayFloor.tools)) return { op: 'ping', seq };
			reset = { fields, content: 0, reasoning: 0, first: true };
			needSnapshot = false;
		}
		if (!previewGap && reset) return dataFrame(reset.fields, reset.content, reset.reasoning, true);
		if (!previewGap && bodyReady() && (fields.content.length > contentOffset ||
			fields.reasoningContent.length > reasoningOffset || toolsChanged())) {
			return dataFrame(fields, contentOffset, reasoningOffset, false);
		}
		if (finalSha && finalSha !== sentFinal) return { op: 'finish', seq: seq + 1, sha256: finalSha };
		if (!previewGap && detached && !sentDetached && !finalSha) return { op: 'interrupt', seq: seq + 1 };
		return { op: 'ping', seq };
	}

	function apply(frame: Frame, ack: Acknowledgement, sentAt: number) {
		if (run && ack.run !== run) {
			// A new gateway owns a different stream. Durable archive uploads continue separately.
			stop();
			return;
		}
		if (ack.superseded || ack.archived || (archiveId && archiveId !== ack.archiveId)) {
			stop(ack.archived === true && !ack.superseded && (!archiveId || archiveId === ack.archiveId));
			return;
		}
		archiveId = ack.archiveId;
		run = ack.run;
		if (frame.op !== 'start' && ack.resetRequired && ack.seq === 0 &&
			(frame.op === 'ping' || frame.seq !== 0)) {
			started = false;
			restoreOnStart = true;
			needSnapshot = false;
			reset = undefined;
			sentFinal = '';
			sentDetached = false;
			sentGap = false;
			seq = contentOffset = reasoningOffset = 0;
			toolLength = 0;
			sentTools = '';
			return;
		}
		started = true;
		seq = ack.seq;
		if (frame.op === 'reset' && reset && ack.seq === frame.seq) {
			reset.first = false;
			reset.content += String(frame.content ?? '').length;
			reset.reasoning += String(frame.reasoningContent ?? '').length;
			if (!frame.resetEnd) return;
			sentTools = reset.fields.toolCalls;
			reset = undefined;
		}
		contentOffset = ack.contentLength;
		reasoningOffset = ack.reasoningLength;
		toolLength = ack.toolLength ?? 0;
		if (frame.op === 'start' && replayFloor) {
			replayFloor.content = Math.max(replayFloor.content, contentOffset);
			replayFloor.reasoning = Math.max(replayFloor.reasoning, reasoningOffset);
			replayFloor.tools = Math.max(replayFloor.tools, toolLength);
			releaseReplay();
		}
		if (!previewGap && (ack.resetRequired || (frame.op === 'start' && restoreOnStart))) {
			restoreOnStart = false;
			reset = undefined;
			needSnapshot = true;
			sentFinal = '';
			sentDetached = false;
			return;
		}
		if (frame.op === 'patch' && frame.toolCalls !== undefined) sentTools = String(frame.toolCalls);
		if (frame.op === 'finish') sentFinal = String(frame.sha256);
		if (frame.op === 'gap') sentGap = true;
		if (frame.op === 'interrupt' || (frame.op === 'gap' && detached)) {
			sentDetached = true;
			const notify = onDetach;
			onDetach = undefined;
			notify?.();
		}
		if (frame.op === 'patch' || frame.op === 'reset') {
			firstBody = false;
			lastChange = sentAt;
		}
	}

	async function send() {
		if (stopped || busy) return;
		busy = true;
		let delay = heartbeatInterval;
		try {
			scope ??= await context();
			if (stopped) return;
			// Keep a lost-ACK packet immutable. A second token may arrive during retry.
			const frame = packet ??= nextFrame();
			// A different tab may have deleted the row even while its own gateway is offline.
			// Check the two indexed lease keys per outgoing HTTP batch/heartbeat, never per token.
			if (scope.stillOwner && !await scope.stillOwner()) {
				stop();
				return;
			}
			const sentAt = Date.now();
			const ack = await archiveRequest<Acknowledgement>(scope.source, 'live', {
				convId, epoch: scope.epoch, archiveId, run, messageId, generation, ...frame
			}, 4000);
			if (stopped) return;
			packet = undefined;
			apply(frame, ack, sentAt);
			// Another browser tab may have committed this record, or the commit ACK was lost.
			// Confirm the exact native row through the binding before replacing a generation.
			if (!stopped && finalSha && ack.publishedSha && ack.publishedSha !== finalSha &&
				ack.publishedSha !== checkedPublication) {
				checkedPublication = ack.publishedSha;
				onPublished?.(ack.publishedSha, scope.epoch);
			}
			retry = 150;
			retryAt = 0;
			if (!stopped) {
				const next = nextFrame().op;
				if (next !== 'ping') delay = next === 'patch' && !firstBody && !finalSha && !detached ?
					Math.max(0, lastChange + batchInterval - Date.now()) : 0;
			}
		} catch (error) {
			const bodyFrame = packet?.op === 'patch' || packet?.op === 'reset';
			if (bodyFrame && error instanceof ArchiveHttpError &&
				(error.status === 413 || error.code === 'live_capacity')) {
				// Never pretend the accepted prefix was the whole message. A small gap
				// announcement and final digest can still complete without more preview bytes.
				packet = undefined;
				reset = undefined;
				previewGap = true;
				delay = 0;
			} else if (error instanceof ArchiveHttpError && [400, 403, 404, 410, 413, 415, 422].includes(error.status)) {
				stop();
			} else {
				delay = retry;
				retryAt = Date.now() + delay;
				retry = Math.min(retry * 2, 5000);
			}
		} finally {
			busy = false;
			schedule(delay);
		}
	}

	schedule(0);
	return {
		resumeReplay() {
			// Same-tab reattachment keeps this writer and its acknowledged and in-flight text.
			// A replayed tool aggregate can legitimately shrink after the old frontier is reached.
			replayFloor = { content: Math.max(contentOffset, fields.content.length),
				reasoning: Math.max(reasoningOffset, fields.reasoningContent.length),
				tools: Math.max(toolLength, fields.toolCalls.length) };
			replaySeen = undefined;
		},
		update(content: string, reasoningContent: string, toolCalls?: string) {
			if (stopped) return;
			if (replayFloor) {
				replaySeen = { content: content.length, reasoning: reasoningContent.length, tools: toolCalls?.length ?? 0 };
				if (content.length < replayFloor.content) content = fields.content;
				if (reasoningContent.length < replayFloor.reasoning) reasoningContent = fields.reasoningContent;
				if (replaySeen.tools < replayFloor.tools) toolCalls = fields.toolCalls;
				releaseReplay();
			}
			fields = { content, reasoningContent, toolCalls: toolCalls ?? fields.toolCalls };
			detached = sentDetached = false;
			schedule(firstBody ? 0 : Math.max(0, lastChange + batchInterval - Date.now()));
		},
		finish(sha256: string) {
			if (stopped) return;
			finalSha = sha256;
			schedule(0);
		},
		interrupt(onSent?: () => void) {
			detached = true;
			if (onSent && (sentDetached || (sentGap && previewGap))) onSent();
			else if (onSent) onDetach = onSent;
			schedule(0);
		},
		stop
	};
}

// Share the HTTP budget across overlapping subtree deletions. A retry sleeping offline
// does not occupy one of the slots needed by another conversation.
const waitingRemovals: Array<() => void> = [];
let activeRemovals = 0;
async function removeRequest(source: string, frame: Frame) {
	if (activeRemovals >= 3) await new Promise<void>(resolve => waitingRemovals.push(resolve));
	else activeRemovals++;
	try {
		await archiveRequest(source, 'live', frame, 4000);
	} finally {
		const next = waitingRemovals.shift();
		if (next) next();
		else activeRemovals--;
	}
}

/** Remove only the transient projection. Published messages retain their archive semantics. */
export async function removeLiveNode(convId: string, messageId: string, generation: number, context: Scope) {
	const { source, epoch } = await context();
	// Retry only the captured generation and incarnation. An old deletion can never target
	// a new writer, even when it reaches the gateway after a long interruption.
	const frame = { convId, epoch, messageId, generation, op: 'remove', seq: 0 };
	const until = Date.now() + 5 * 60_000;
	let delay = 150;
	for (;;) {
		try {
			await removeRequest(source, frame);
			return true;
		} catch (error) {
			if (error instanceof ArchiveHttpError && error.status === 410) return true;
			if (Date.now() >= until || (error instanceof ArchiveHttpError &&
				[400, 403, 404, 413, 415, 422].includes(error.status))) return false;
			await new Promise<void>((resolve) => setTimeout(resolve, delay));
			delay = Math.min(delay * 2, 5000);
		}
	}
}
