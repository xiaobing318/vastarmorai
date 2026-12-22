"""The public site is a collection of independently verified records, not one text blob."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from urllib.parse import quote, unquote, urlsplit


ORIGIN = "https://www.vastarmor.com.cn"
SERIES = ("superAlloy", "Alloy", "StarrySky", "Explorer", "eGPU-Dock", "Radeon-AI-PRO")
SEEDS = tuple(ORIGIN + path for path in (
    "/", "/vga/", "/download/", "/news/", "/network/", "/Manual/", "/policy/",
    "/wallpaper/", "/about/", "/brand/", "/privacyclause/", "/useclause/",
))


@dataclass(frozen=True, slots=True)
class Record:
    path: str
    source_url: str
    title: str
    page_type: str
    body: str
    key: str
    locator: str
    facts: dict = field(default_factory=dict)
    related_urls: tuple[str, ...] = ()
    asset_urls: tuple[str, ...] = ()
    source_only: bool = False

    @property
    def identity_key(self) -> str | None:
        if self.page_type in {"product_detail", "driver_entry"}:
            metadata = {"source_url": self.source_url, "page_type": self.page_type}
            return business_key(self.path, metadata, self.body, self.facts)
        return self.key


@dataclass(frozen=True, slots=True)
class Page:
    records: tuple[Record, ...]
    links: tuple[str, ...] = ()
    assets: tuple[str, ...] = ()
    # Navigation and sitemap references can reveal gaps. Only links prove catalogue membership.
    references: tuple[str, ...] = ()
    columns: tuple[tuple[str, str, str], ...] = ()
    single_pages: tuple[tuple[str, str, str], ...] = ()


def sku_list(model: str) -> list[str]:
    codes = [item.strip().upper() for item in model.split("/")]
    if not all(re.fullmatch(r"[A-Z0-9][A-Z0-9-]{2,63}", code) for code in codes):
        raise ValueError("产品编号为空或格式不明确")
    if len(set(codes)) != len(codes):
        raise ValueError("同一条目中出现重复的产品编号")
    return codes


def wallpaper_filter(url: str) -> tuple[str, str] | None:
    """Only the public category or year filter, never user-generated query parameters."""
    parsed = urlsplit(url)
    key, _, raw = parsed.query.partition("=")
    if (not re.fullmatch(r"/wallpaper(?:_\d+)?/", parsed.path)
            or url != f"{ORIGIN}{parsed.path}?{parsed.query}" or len(raw) > 288):
        return None
    value = unquote(raw)
    if key == "ext_date" and re.fullmatch("[0-9]{4}", raw):
        return "日期", value
    if key == "ext_type" and re.fullmatch(r"[\w-]{1,32}", value) and quote(value) == raw:
        return "分类", value
    return None


# Only old seed catalogues lack a role. Newly parsed pages supply it explicitly.
_SEED_ROLES = {
    "Products/index.md": "products",
    "Products/GraphicsCards/index.md": "graphics_cards",
    "ServiceSupport/index.md": "support",
    "SocialMedia/index.md": "media",
    "SalesNetwork/index.md": "sales",
    "AboutVASTARMOR/index.md": "company",
}


def identify(path: str, metadata: dict, body: str) -> str | None:
    """Source alias used to find a record within a crawl or a legacy seed."""
    kind = metadata.get("page_type")
    source = urlsplit(metadata.get("source_url", ""))
    if source.hostname not in {"www.vastarmor.com", "www.vastarmor.com.cn"}:
        return None
    if kind == "wallpaper_filter_catalog" and wallpaper_filter(metadata["source_url"]):
        return f"{kind}:{source.path}?{source.query}"
    if kind in {"product_detail", "news_article", "product_series", "news_catalog", "wallpaper_catalog",
                "driver_group", "website_terms", "site_column", "site_article"}:
        return f"{kind}:{source.path}"
    if kind == "catalog":
        role = metadata.get("catalog_role") or _SEED_ROLES.get(path)
        return f"catalog:{role}" if role else None
    if kind == "driver_entry":
        row = re.search(r"^\|\s*产品编号\s*\|([^|\n]+)\|", body, re.MULTILINE)
        if row:
            return "driver_entry:" + "/".join(sorted(sku_list(row[1])))
        return None
    if kind == "wallpaper":
        name = re.search(r"官网条目名称[：:]\s*([^。\n]+)", body)
        return "wallpaper:" + name[1].strip() if name else None
    if kind in {"user_manual", "warranty_policy"}:
        return f"{kind}:{metadata.get('applies_to', 'graphics_cards')}"
    if kind in {"driver_catalog", "official_channels", "about", "brand_vision", "partner_stores",
                "distributor_contacts"}:
        return f"official:{kind}"
    return None


def business_key(path: str, metadata: dict, body: str, facts: dict | None = None) -> str | None:
    """Identify each product by the entire official SKU group and each driver by its platform set."""
    facts = facts or {}
    alias = identify(path, metadata, body)
    if not alias:
        return None
    kind = metadata["page_type"]
    if kind == "product_detail":
        model = re.search(r"^- 产品编号[：:]\s*([^\n]+)", body, re.MULTILINE)
        codes = facts.get("skus") or (sku_list(model[1]) if model else ())
        return "product_detail:" + "/".join(sorted(codes)) if codes else None
    if kind == "driver_entry":
        systems = [row["system"] for row in facts.get("drivers", ())]
        if not systems:
            systems = re.findall(r"^\| ([^|\n]+) \|(?:[^|\n]*\|){3} \[[^\n]+\]\(", body, re.MULTILINE)
        return alias + ":" + "/".join(sorted(systems)) if systems else None
    return alias
