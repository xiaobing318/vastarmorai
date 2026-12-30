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
    assert 0.1 <= report["intervalSeconds"] <= 5 and 1 <= report["windowMinutes"] <= 10
    assert report["reset"] and report["cursor"] and len(report["samples"]) <= 6000
    assert len(report["requests"]) <= 20
    await expect(tab).to_have_attribute("aria-selected", "true")
    page = admin.locator(".resource-page")
    await expect(page.locator(".res-volume").first).to_be_visible(timeout=15_000)
    await expect(page.locator(".res-requests")).to_be_visible()
    minutes = page.locator("input[name=windowMinutes]")
    seconds = page.locator("input[name=intervalSeconds]")
    await expect(minutes).to_have_value(str(report["windowMinutes"]))
    await expect(seconds).to_have_value(f"{report['intervalSeconds']:g}")
    await minutes.fill("1")
    await seconds.fill("0.1")
    await expect(page.locator(".res-settings button.primary")).to_be_enabled()
    await expect(page.locator(".res-services")).to_have_count(0)
    await admin.get_by_role("tab", name="MCP Servers", exact=True).click()
    await expect(page).to_have_count(0)
