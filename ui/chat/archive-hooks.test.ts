import { beforeEach, expect, it, vi } from 'vitest';
import { AttachmentType } from '$lib/enums/attachment.enums';
import type { DatabaseMessageExtra } from '$lib/types';
import {
	commitArchiveBinding, beginArchiveSubmission, completeArchiveSubmission, copyDraftBindings,
	copySubmission, hasArchiveBinding, rememberEditedSlots, rememberUploadedFile
} from '$lib/services/archive-hooks';

const sink = vi.hoisted(() => ({
	mark: vi.fn(async () => undefined),
	activate: vi.fn(async () => undefined),
	probe: vi.fn(),
	save: vi.fn(async () => undefined)
}));
vi.mock('$lib/services/session-archive', () => ({
	prepareArchiveIntent: sink.probe,
	markArchiveSubmission: sink.mark,
	retainOriginals: sink.save
}));
beforeEach(() => {
	vi.clearAllMocks();
	sink.probe.mockResolvedValue(sink.activate);
});

function textExtra(name: string, content: string): DatabaseMessageExtra {
	return { type: AttachmentType.TEXT, name, content };
}

it('retains the original bytes and keeps its File out of the exported WebUI extra', async () => {
	const bytes = new Uint8Array([239, 187, 191, 97]);
	const file = new File([bytes], 'sample.txt', { type: 'text/plain' });
	const extra = textExtra(file.name, 'a');
	rememberUploadedFile(extra, file);
	expect(sink.save).not.toHaveBeenCalled();
	expect(JSON.parse(JSON.stringify(extra))).toEqual({ type: AttachmentType.TEXT, name: 'sample.txt', content: 'a' });
	expect(structuredClone(extra)).toEqual({ type: AttachmentType.TEXT, name: 'sample.txt', content: 'a' });
	expect(hasArchiveBinding({ extras: [extra] }, 'c')).toBe(true);
	await commitArchiveBinding('c', 'u', [extra]);
	expect(sink.save).toHaveBeenCalledWith('c', 'u', [{ index: 0, file }], undefined);
	expect(new Uint8Array(await file.arrayBuffer())).toEqual(bytes);
});

it('keeps original slots correct when editing or forking a message with duplicate file names', async () => {
	const existing = [textExtra('same', 'first'), textExtra('same', 'second')];
	const added = textExtra('same', 'third');
	const upload = new File(['third'], 'same');
	rememberUploadedFile(added, upload);
	const merged = [existing[1], added];
	rememberEditedSlots(merged, 'first-node', existing, [existing[1]]);
	const previous = { id: 'first-node', extra: existing };
	await commitArchiveBinding('c', 'child', merged, previous);
	expect(sink.save).toHaveBeenCalledWith('c', 'child', [{index: 1, file: upload}], {
		messageId: 'first-node', slots: [{from: 1, index: 0}]
	});
	const removedAll: DatabaseMessageExtra[] = [];
	rememberEditedSlots(removedAll, 'first-node', existing, []);
	expect(hasArchiveBinding({ extras: removedAll, previous }, 'c')).toBe(true);
	await commitArchiveBinding('c', 'first-node', removedAll, previous);
	expect(sink.save).toHaveBeenLastCalledWith('c', 'first-node', [], {messageId: 'first-node', slots: []});
});

it('carries a pending edit through a clone and only redeems its original UI action', async () => {
	const file = new File(['<svg/>'], 'a.svg', {type: 'image/svg+xml'});
	const extras = [textExtra(file.name, 'preview')];
	rememberUploadedFile(extras[0], file);
	beginArchiveSubmission('c')(extras);
	const edited = structuredClone(extras);
	copyDraftBindings(extras, edited);
	copySubmission(extras, edited);
	await commitArchiveBinding('other', 'u2', edited);
	await completeArchiveSubmission(edited, 'other');
	expect(sink.mark).not.toHaveBeenCalled();
	expect(sink.activate).not.toHaveBeenCalled();
	await commitArchiveBinding('c', 'u', edited);
	expect(sink.mark).toHaveBeenCalledWith('c', expect.any(String));
	expect(sink.save).toHaveBeenCalledWith('c', 'u', [{index: 0, file}], undefined);
	await completeArchiveSubmission(edited, 'c');
	await completeArchiveSubmission(edited, 'c');
	await completeArchiveSubmission(extras, 'c');
	await completeArchiveSubmission([], 'c');
	expect(sink.probe).toHaveBeenCalledTimes(1);
	expect(sink.activate).toHaveBeenCalledTimes(1);
});
