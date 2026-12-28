import { render } from 'svelte/server';
import { expect, it, vi } from 'vitest';
import SidebarNavigation from '$lib/components/app/navigation/SidebarNavigation/SidebarNavigation.svelte';
import { activateMobileMenu } from '$lib/services/mobile-navigation';

// Render the patched sidebar with its own state logic, without opening a database or a chat.
const state = vi.hoisted(() => ({
	deviceStore: { isMobile: true },
	uiStore: { isSidebarExpanded: false },
	settingsStore: { config: {} },
	conversationsStore: {
		conversations: [],
		activeConversation: { id: 'current', name: '双卡 < 三卡' }
	},
	page: { params: { id: 'current' }, url: { hash: '#/chat/current' } }
}));
vi.mock('$app/state', () => ({ page: state.page }));
vi.mock('$lib/stores', () => state);
vi.mock('$lib/constants', () => ({ APP_NAME: 'Test chat', ROUTES: { START: '/', SEARCH: '/search' } }));
vi.mock('$lib/hooks/use-keyboard-shortcuts.svelte', () => ({ useKeyboardShortcuts: () => ({}) }));
vi.mock('$lib/hooks/use-marquee-selection.svelte', () => ({ useMarqueeSelection: () => ({}) }));
vi.mock('$lib/services/router.service', () => ({ RouterService: {} }));
vi.mock('$lib/utils', () => ({ buildConversationTree: () => [] }));
vi.mock('$lib/components/app', () => {
	const stub = () => {};
	return {
		ActionIcon: stub, Logo: stub, SidebarNavigationActions: stub,
		SidebarNavigationConversationList: stub, DialogConversationRename: stub,
		DialogManageModels: stub, DialogMcpServers: stub, DialogModelInformation: stub,
		DialogSettingsChat: stub
	};
});

function sidebar(mobile: boolean, expanded: boolean, id = 'current', hash = '#/chat/' + id) {
	state.deviceStore.isMobile = mobile;
	state.uiStore.isSidebarExpanded = expanded;
	state.page.params.id = id;
	state.page.url.hash = hash;
	return render(SidebarNavigation).body;
}

it('disables the close control and the conversation list only in the folded mobile menu', () => {
	const folded = sidebar(true, false);
	expect(folded.match(/<div\b[^>]*\sinert\b/g)).toHaveLength(2);
	expect(folded).not.toContain('role="button"');
	expect(folded).toContain('双卡 &lt; 三卡');
	for (const other of [sidebar(true, true), sidebar(false, false), sidebar(false, true)]) {
		expect(other).not.toMatch(/\sinert\b|双卡/);
	}
});

it('never labels a new route with the previous conversation or covers mobile search', () => {
	const loading = sidebar(true, false, 'next');
	expect(loading).toContain('Test chat');
	expect(loading).not.toContain('双卡');
	expect(sidebar(true, true, '', '#/search')).not.toContain('<aside');
	expect(sidebar(false, false, '', '#/search')).toContain('<aside');
});

function expanded(initial: 'body' | 'editing' | 'dialog') {
	const focus = vi.fn();
	const dismiss = vi.fn();
	const active = { closest: () => initial === 'editing' ? {} : null };
	const page = Object.assign(new EventTarget(), { body: {}, activeElement: active });
	if (initial === 'body') page.body = active;
	const menu = { ownerDocument: page, querySelector: () => ({ focus }) } as unknown as HTMLElement;
	const release = activateMobileMenu(menu, dismiss);
	function press(target: 'menu' | 'body' | 'dialog', key = 'Escape', ime = false, consumed = false) {
		const event = new Event('keydown', { bubbles: true, cancelable: true });
		const stop = vi.spyOn(event, 'stopPropagation');
		Object.defineProperties(event, {
			target: { value: target === 'body' ? page.body : {} },
			key: { value: key }, isComposing: { value: ime },
			composedPath: { value: () => target === 'menu' ? [menu, page] : [page] }
		});
		if (consumed) event.preventDefault();
		page.dispatchEvent(event);
		return { stopped: stop.mock.calls.length > 0, prevented: event.defaultPrevented };
	}
	return { focus, dismiss, press, release };
}

it('consumes menu Escape before the underlying message editor and releases its listener', () => {
	const { focus, dismiss, press, release } = expanded('editing');
	expect(focus).toHaveBeenCalledWith({ preventScroll: true });
	expect(press('menu', 'Tab').stopped).toBe(false);
	expect(press('menu', 'Escape', true)).toEqual({ stopped: true, prevented: false });
	expect(press('menu', 'Escape', false, true).stopped).toBe(true);
	expect(dismiss).not.toHaveBeenCalled();
	expect(press('menu')).toEqual({ stopped: true, prevented: true });
	expect(dismiss).toHaveBeenCalledOnce();
	release();
	expect(press('menu')).toEqual({ stopped: false, prevented: false });
});

it('takes focus on resize, handles a click on blank space and respects a separate dialog', () => {
	const menu = expanded('body');
	expect(menu.focus).toHaveBeenCalledOnce();
	expect(menu.press('body').stopped).toBe(true);
	expect(menu.dismiss).toHaveBeenCalledOnce();
	menu.release();
	const dialog = expanded('dialog');
	expect(dialog.focus).not.toHaveBeenCalled();
	expect(dialog.press('dialog').stopped).toBe(false);
	expect(dialog.dismiss).not.toHaveBeenCalled();
	dialog.release();
});
