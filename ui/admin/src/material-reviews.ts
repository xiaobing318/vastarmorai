import type { ReviewCounts } from './review-sheets';
import type { Localize } from './api';
import type { ReviewDecision, Reviews, ReviewStatus } from './materials';

export const reviewScopes = ['pending', 'deferred', 'restricted'] as const;
export type ReviewScope = typeof reviewScopes[number];
export type ReviewFilter = ReviewStatus | 'unverified';
type Item = Reviews['items'][number];

// The default document filter covers both explicit decisions and conflicts.
// Count occurrences across all sheets, independently of document pagination.
export function reviewTotals(counts?: ReviewCounts) {
  return {
    pending: counts ? counts.pending + counts.conflict : undefined,
    deferred: counts?.deferred,
    restricted: counts?.restricted,
  };
}

export function scopeLabel(scope: ReviewScope, t: Localize) {
  switch (scope) {
    case 'pending': return t('需处理', 'Needs attention');
    case 'deferred': return t('已搁置', 'Deferred');
    case 'restricted': return t('受限事实', 'Restricted facts');
  }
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
