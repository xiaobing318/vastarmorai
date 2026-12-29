"""Check the production resources tab against an isolated, authenticated admin listener."""
from __future__ import annotations

import re

from playwright.async_api import Page, expect


async def check_resources(admin: Page) -> None:
    tab = admin.get_by_role("tab", name=re.compile(r"^(资源监控|Resources)$"))
    async with admin.expect_response("**/vastarmorai/admin/api/resources") as response:
        await tab.click()
    reply = await response.value
    assert reply.ok and reply.headers.get("cache-control") == "no-store"
    report = await reply.json()
    assert report["intervalSeconds"] == 5 and len(report["samples"]) <= 180
    assert len(report["requests"]) <= 20
    await expect(tab).to_have_attribute("aria-selected", "true")
    page = admin.locator(".resource-page")
    await expect(page.locator(".res-volume").first).to_be_visible(timeout=15_000)
    await expect(page.locator(".res-requests")).to_be_visible()
    await expect(page.locator(".res-period button[aria-pressed=true]")).to_have_text(re.compile(r"^15 "))
    await page.locator(".res-period button").first.click()
    await expect(page.locator(".res-period button[aria-pressed=true]")).to_have_text(re.compile(r"^1 "))
    services = admin.get_by_role("tab", name=re.compile(r"^(服务管理|Services)$"))
    await services.click()
    await expect(page).to_have_count(0)
