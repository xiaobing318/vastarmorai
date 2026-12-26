import type { Localize } from './api';

export const primary = ['workbench', 'browse', 'knowledge', 'reviews', 'settings'] as const;
export const website = ['browse', 'coverage', 'collection'] as const;
export const tasks = ['reviews', 'importReviews', 'analysis', 'jobs', 'history'] as const;
export type View = typeof primary[number] | typeof website[number] | typeof tasks[number] | 'versions';

export function viewLabel(view: View, t: Localize, main = false) {
  switch (view) {
    case 'workbench': return t('工作台', 'Workbench');
    case 'browse': return main ? t('官网资料', 'Official website') : t('资料浏览', 'Browse');
    case 'knowledge': return t('后台录入', 'Imports');
    case 'reviews': return main ? t('任务与审核', 'Tasks & review') : t('官网审核', 'Website review');
    case 'settings': return t('共用设置', 'Shared settings');
    case 'versions': return t('版本与备份', 'Versions & backups');
    case 'coverage': return t('覆盖情况', 'Coverage');
    case 'collection': return t('采集设置', 'Collection settings');
    case 'importReviews': return t('录入审核', 'Import review');
    case 'analysis': return t('理解核查', 'Analysis review');
    case 'jobs': return t('录入任务', 'Import jobs');
    case 'history': return t('更新记录', 'History');
  }
}

export function primaryView(view: View) {
  if (website.some(key => key === view)) return 'browse';
  if (tasks.some(key => key === view)) return 'reviews';
  return view;
}

export function moveFocus(event: KeyboardEvent) {
  if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey) return;
  const target = event.currentTarget as HTMLButtonElement;
  const buttons = [...target.parentElement!.querySelectorAll('button:not(:disabled)')] as HTMLButtonElement[];
  const i = buttons.indexOf(target);
  let next;
  switch (event.key) {
    case 'ArrowRight': next = (i + 1) % buttons.length; break;
    case 'ArrowLeft': next = (i + buttons.length - 1) % buttons.length; break;
    case 'Home': next = 0; break;
    case 'End': next = buttons.length - 1; break;
    default: return;
  }
  event.preventDefault();
  buttons[next]?.focus();
}
