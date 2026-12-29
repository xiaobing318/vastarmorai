"""Controlled records and queries for source-bound knowledge retrieval."""
from __future__ import annotations

from pathlib import Path

from tests.evidence_fixtures import reviewed

from vastarmorai_mcp_materials import database, knowledge
from vastarmorai_mcp_materials.config import MaterialSettings


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src/vastarmorai-mcp-materials/vastarmorai-mcp-materials.json"
SETTINGS = MaterialSettings(Path("."), 5, 10, 6000, 24000)
HEAD = database.Head(2, 1, None, 5, "0" * 32)


def _record(cards=2, median=143.1, **changes):
    return {"source": "A1", "model": "Qwen4-35B-A3B", "quantization": "Q6_K", "gpu": "Radeon AI PRO R9700",
            "mode": "native", "split": "", "channel": "batched", "category": "", "metric": "total_tps",
            "pp": 2048, "tg": 128, "ctx": 98304, "concurrency": 8, "sample_count": 1, "rounds": 1,
            "minimum": median, "median": median, "maximum": median, "cards": cards, **changes}


def _entry(facts=(), *, dataset="本机", records=(), **part):
    return reviewed({"dataset": dataset, "name": "private.pdf", "overview": "未核实概述", "fragments": [
        {"facts": list(facts), "records": list(records), "visual": True, "location": "第一页", **part},
    ]})


def _search(items, query, *, settings=SETTINGS, limit=5):
    result = knowledge.search(settings, HEAD, items, query, limit)
    return "\n".join(row["content"] for row in result["results"])
