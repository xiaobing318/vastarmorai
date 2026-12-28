"""Shared CLI and native-dialog wording for one verified import plan."""
from __future__ import annotations

from pathlib import Path
import signal
import sys
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .materials_sync.import_materials import Plan, Result


CANCELLING = "已请求取消。若已提交停服，请等待资料切换或回滚安全结束。"


def describe(plan: Plan) -> str:
    transfer = plan.transfer
    lines = [
        f"导入文件  {plan.source}",
        f"内容  {'整库' if transfer.complete else '单版'}，共 {len(transfer.versions)} 个版本，生效版本 {transfer.active}",
        f"大小  {transfer.size:,} 字节",
        f"SHA-256  {transfer.sha256}",
        f"目标资料库  {plan.target}",
        "替换前将备份原资料库和关联目录。" if plan.exists else "目标尚无资料库，将新建资料库。",
    ]
    if plan.run_id:
        lines += [f"服务运行号  {plan.run_id}", "将等待当前资料任务完成并保存，再停止本次服务。"]
    lines.append("导入后请手动启动服务。")
    return "\n".join(lines)


def receipt(result: Result) -> str:
    lines = [f"资料库  {result.target}", f"共 {len(result.versions)} 个版本，生效版本 {result.active}"]
    if result.backup is not None:
        lines.append(f"原资料备份  {result.backup}")
    if result.cleanup_warning:
        lines.extend(["清理警告  资料库已生效，无需重复导入。", result.cleanup_warning])
    lines.append("请手动启动服务以使用新资料。")
    return "\n".join(lines)


def import_from_cli(config: Path, source: Path, *, replace: bool) -> int:
    from .materials_sync.import_materials import import_materials, inspect_import

    if not config.is_file():
        raise ValueError("尚未创建运行配置，请先执行 --Initialize")
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    def progress(message: str) -> None:
        # A closed output pipe must not abort a filesystem transaction.
        try:
            print(message, flush=True)
        except OSError:
            pass

    # The engine checks cancellation before committing shutdown. Do not inject
    # KeyboardInterrupt while the database and its companion files are moving.
    handle = threading.current_thread() is threading.main_thread()
    if handle:
        previous = signal.signal(signal.SIGINT, cancel)
    try:
        progress("正在核验资料文件和目标配置。可按 Ctrl+C 请求取消。")
        plan = inspect_import(config, source.expanduser().absolute())
        if cancelled:
            raise InterruptedError("已取消导入，未执行停服或替换")
        progress(describe(plan))
        if plan.exists and not replace:
            raise FileExistsError("已有资料库，未执行停服或替换。确认备份并替换请加 --Replace")
        result = import_materials(plan, replace=replace, progress=progress, cancelled=lambda: cancelled)
        progress("导入完成\n" + receipt(result))
        return 0
    except InterruptedError as exc:
        print(str(exc) or "已取消导入", file=sys.stderr)
        return 130
    finally:
        if handle:
            signal.signal(signal.SIGINT, previous)
