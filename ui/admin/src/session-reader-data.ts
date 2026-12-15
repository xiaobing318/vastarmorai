import type { ArchivedMessage, MessageBatch, Original } from './session-data';

export interface ArchiveBody {
  message: ArchivedMessage;
  originals: Original[];
  revision: number;
}

export function archiveBodies(batch: MessageBatch | null, revision: number): Map<string, ArchiveBody> {
  const records = new Map<string, ArchiveBody>();
  if (!batch) return records;
  for (const message of batch.messages) records.set(message.id, { message, originals: [], revision });
  for (const original of batch.originals) records.get(original.messageId)?.originals.push(original);
  return records;
}
