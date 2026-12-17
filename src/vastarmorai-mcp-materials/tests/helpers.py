from __future__ import annotations

from pathlib import Path

from vastarmorai_mcp_materials.config import AppConfig, MaterialSettings, ServerSettings


def make_config(
    root: Path,
    preferred_port: int = 8383,
    *,
    per_result_limit: int = 6000,
    total_limit: int = 24000,
) -> AppConfig:
    return AppConfig(
        path=root.parent / "test-config.json",
        protocol_version="2025-06-18",
        server=ServerSettings(
            name="vastarmorai Test",
            host="127.0.0.1",
            preferred_port=preferred_port,
            port_search_limit=20,
            mcp_path="/mcp",
            health_path="/health",
            allowed_origins=("http://127.0.0.1:8282",),
        ),
        materials=MaterialSettings(
            root=root,
            default_limit=5,
            max_limit=10,
            per_result_character_limit=per_result_limit,
            total_character_limit=total_limit,
        ),
    )


def write_material(
    root: Path,
    relative_path: str,
    *,
    title: str,
    source_url: str,
    body: str,
    related_urls: tuple[str, ...] = (),
    page_type: str = "test_page",
    collected_at: str = "2026-08-15",
    verified_at: str = "2026-08-15",
    transcription_status: str = "not_required",
    source_status: str | None = "body_verified",
    image_transcription_status: str | None = None,
) -> Path:
    target = root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    related = ", ".join(f'"{url}"' for url in related_urls)
    statuses = "".join(
        f'{name} = "{value}"\n'
        for name, value in (("source_status", source_status), ("image_transcription_status", image_transcription_status))
        if value is not None
    )
    target.write_text(
        "+++\n"
        f'title = "{title}"\n'
        f'source_url = "{source_url}"\n'
        f'page_type = "{page_type}"\n'
        f'collected_at = "{collected_at}"\n'
        f'verified_at = "{verified_at}"\n'
        'language = "zh-CN"\n'
        f"related_urls = [{related}]\n"
        f'transcription_status = "{transcription_status}"\n'
        f"{statuses}"
        "+++\n\n"
        f"# {title}\n\n"
        f"{body}\n",
        encoding="utf-8",
    )
    return target
