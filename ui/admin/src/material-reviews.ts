import type { Overview, ReviewDecision, Reviews, ReviewStatus } from './materials';

export const reviewScopes = ['pending', 'unverified'] as const;
export type ReviewScope = typeof reviewScopes[number];
export type ReviewFilter = ReviewStatus | 'unverified';
type Item = Reviews['items'][number];

// The API's pending total includes candidates that lack independent verification.
export function reviewTotals(counts: Overview['reviewCounts']) {
  return {
    pending: counts ? Math.max(0, counts.pending - (counts.unverifiedCount ?? 0)) : undefined,
    unverified: counts?.unverifiedCount,
  };
}

function verified(item: Item) {
  return item.method === 'understanding' && item.proof?.stage === 'verify';
}

export function groupReviews(items: Item[]) {
  const groups: Record<ReviewFilter, Item[]> = { pending: [], unverified: [], approved: [], rejected: [], revoked: [] };
  for (const item of items) {
    const key = item.status === 'pending' && !verified(item) ? 'unverified' : item.status;
    groups[key].push(item);
  }
  return groups;
}

export function filterReviews(items: Item[], search: string) {
  const term = search.trim().normalize('NFC').toLowerCase();
  if (!term) return items;
  return items.filter(item => [item.title, item.url, item.text, item.scope, item.condition, item.path, item.locator]
    .some(value => value?.normalize('NFC').toLowerCase().includes(term)));
}

export function canDecide(items: Item[], action: ReviewDecision['action']) {
  if (!items.length || items.length > 50 || new Set(items.map(item => item.id)).size !== items.length) return false;
  return items.every(item => {
    if (action === 'revoke') return item.status === 'approved';
    if (item.status !== 'pending') return false;
    return action === 'reject' || (verified(item) && !item.error && !!item.text.trim());
  });
}
