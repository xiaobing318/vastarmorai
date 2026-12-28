/** Bind only while the expanded sidebar covers the chat. */
export function activateMobileMenu(menu: HTMLElement, dismiss: () => void) {
	const page = menu.ownerDocument;
	const active = page.activeElement;
	if (!active || active === page.body || active === page.documentElement || active.closest('[inert]')) {
		// The logo becomes a link, leaving the close control as the first button.
		menu.querySelector('button')?.focus({ preventScroll: true });
	}

	function escape(event: KeyboardEvent) {
		if (event.key !== 'Escape') return;
		const inPage = event.target === page.body || event.target === page.documentElement;
		if (!inPage && !event.composedPath().includes(menu)) return;

		// An editor behind the menu still has a window-level Escape listener.
		event.stopPropagation();
		if (event.defaultPrevented || event.isComposing) return;
		event.preventDefault();
		dismiss();
	}

	page.addEventListener('keydown', escape);
	return () => page.removeEventListener('keydown', escape);
}
