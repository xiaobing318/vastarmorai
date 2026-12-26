"""Disallow empty replacement copies after suppressing inseparable frame readings."""

from vastarmorai_mcp_materials.fragment_scope import frame_key

from .summary_policy import MissingSummary


def usable(parts):
    """Independent literal passages, decisions and measured chart records survive a summary gap."""
    return any(part.get("summary", "").strip() or part.get("text", "").strip()
               or part.get("facts") or part.get("records") for part in parts)


def require_evidence(parts, gaps):
    if usable(parts):
        return
    if any(gap.get("reason") == "unsupported" for gap in gaps):
        # An unread image may still supply an independent passage when a projector is available.
        raise ValueError("原件需要视觉投影，当前模型无法读取")
    frames = {frame_key(part) for part in parts if part.get("visual")}
    gaps = [gap for gap in gaps if frame_key(gap) in frames and gap.get("attempts")]
    if not gaps:
        raise ValueError("隔离后没有可用内容，无法确认缺失位置")
    gap = max(gaps, key=lambda row: row["attempts"])
    label = gap["location"]
    if gap.get("name"):
        label = f"{gap['name']} · {label}"
    raise MissingSummary(label, terminal=True, attempts=gap["attempts"])
