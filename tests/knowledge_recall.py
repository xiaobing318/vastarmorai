"""Read-only per-channel diagnostic for the isolated 97-file performance corpus.

Run measure(db, gateway) inside the tests.knowledge_live deployment after indexing.
Every channel sees the same real question vector. Report raw nearest neighbours
separately from the configured similarity cutoff and the MCP's eligibility gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from time import monotonic

from vastarmorai_mcp_materials import (
    database, embedding_client, knowledge, knowledge_vectors, retrieval, vector_store,
)
from vastarmorai_mcp_materials.config import EmbeddingSettings, MaterialSettings, current_embedding
from vastarmorai_mcp_materials.terms import _normalise
from vastarmorai_service_manager import processes, state


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    target: str | int | None
    group: str


_PAIR = "R9700 双卡 Qwen4-35B-A3B Q6_K 原生批量总吞吐，输入{} 生成128 上下文98304 并发8"
_CASES = (
    Case("platform", "测试环境使用什么操作系统、处理器和系统内存？", "platform", "table"),
    Case("matrix", "模型测试覆盖情况表中哪些组合标注了有实测？", "matrix", "table"),
    Case("bars", "比较批量总吞吐量的柱状图", "total_tps", "chart"),
    Case("latency", "对比输出延迟的图表，单位为秒", "latency_s", "chart"),
    Case("paraphrase", "Which operating system and processor powered the workstation?", "platform", "disjoint"),
    Case("short", _PAIR.format(512), 512, "differentValues"),
    Case("long", _PAIR.format(2048), 2048, "differentValues"),
    Case("missing", "R9700 四卡 Qwen4-35B-A3B 批量总吞吐量", None, "negative"),
    Case("unrelated", "珊瑚礁生态恢复与海水酸化之间的关系", None, "negative"),
)


_DEVICES = (*(f"Radeon AI PRO R9700 × {n}" for n in (1, 2, 3)), "Radeon 8060S Graphics × 1",
            "Radeon AI PRO R9600D × 1", "Radeon AI PRO R9600D × 2")
_PDF_HEADER = "模型 " + " ".join(_DEVICES)
_PDF_ROW = re.compile(r"[A-Za-z][\w.-]*(?: (?:有实测|—)){6}")
_OS = re.compile(r"^(?:\*\*)?操作系统(?:\*\*)? +Ubuntu 26\.04\.1 LTS$", re.M)


def _citable(fragments: list[dict]) -> bool:
    return any(part.get("facts") or part.get("records") for part in fragments)


def _table_rows(part: dict) -> dict[str, set[str]]:
    """Derive the expected tool lines from reviewed literals, never from the overview."""
    rows = {"matrix": set(), "platform": set(), "paraphrase": set()}
    literals = [text for text in part.get("literals", ()) if text in part.get("facts", ())]
    text = "\n".join(literals)
    os_known = _OS.search(text)
    # The two-page PDF wraps column headings, but keeps the six statuses on each model line.
    if _PDF_HEADER in " ".join(text.split()):
        rows["matrix"].update(line for line in text.splitlines() if _PDF_ROW.fullmatch(line) and "有实测" in line)
    if os_known:
        for line in text.splitlines():
            if (line.partition(" AMD ")[0] in _DEVICES
                    and re.search(r" AMD .+\d.* \d+\.\d+ GiB \d+\.\d+ GiB$", line)):
                rows["platform"].add(line)
                rows["paraphrase"].add(line)
    # Each approved Markdown row includes its own header and divider.
    for fact, ref in zip(part.get("facts", ()), part.get("factRefs", ())):
        if not ref["row"] or fact not in literals or len(fact.splitlines()) != 3:
            continue
        titles, rule, cells = ([cell.strip() for cell in line.strip("|").split("|")] for line in fact.splitlines())
        if not (len(titles) == len(rule) == len(cells) == 4 and all(re.fullmatch(":?-{3,}:?", s) for s in rule)):
            continue
        fields = [f"{title} {value}" for title, value in zip(titles, cells, strict=True)]
        if (titles[0] == "模型" and tuple(titles[1:]) in (_DEVICES[:3], _DEVICES[3:])
                and re.fullmatch(r"[A-Za-z][\w.-]*", cells[0]) and "有实测" in cells[1:]
                and set(cells[1:]) <= {"有实测", "—"}):
            rows["matrix"].add("\t".join(fields))
        if (os_known and titles == ["显卡配置", "处理器", "系统内存", "单 GPU 显存"] and cells[0] in _DEVICES
                and re.fullmatch(r"AMD .+\d.*", cells[1]) and re.fullmatch(r"\d+\.\d+ GiB", cells[2])):
            rows["platform"].add("\t".join(fields[:3]))
            rows["paraphrase"].add("\t".join(fields))
    return rows


def _metric(row: dict) -> str | None:
    if ((row["metric"] == "total_tps" and row["channel"] == "batched")
            or (row["metric"] == "latency_s" and row["channel"] in ("fixed", "speed"))):
        return row["metric"]
    return None


def _instance(db: Path, gateway: str) -> tuple[str, EmbeddingSettings]:
    home = db.parents[2]
    config = home / "config/vastarmorai.json"
    if (not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", gateway)
            or db != state.data_dir(config, base=home / "data") / "materials.sqlite3"):
        raise ValueError("资料库与本机隔离实例路径不一致")
    directory = state.state_dir(config, base=home / "state")
    current = state.read_state(directory)
    if (not current or current["configPath"] != str(config) or current["endpoints"]["gateway"] != gateway
            or not re.fullmatch(r"[a-f0-9]{32}", current["runId"]) or not processes.is_alive(current["supervisor"])):
        raise RuntimeError("本机实例已切换或退出")
    service = current["processes"].get("embedding")
    descriptor = directory / current["runId"] / "materials-embedding.json"
    settings = current_embedding(MaterialSettings(home, 3, 10, 6000, 24000, db, embedding_state=descriptor))
    if (not service or not settings or settings.pid != service["pid"] or settings.port != service["port"]
            or abs(settings.started - service["createTime"]) >= 0.001 or not processes.is_alive(service)):
        raise RuntimeError("本次运行没有可核验的嵌入服务")
    return current["runId"], settings


def _expected(entries: dict) -> dict:
    """Ground labels in the original page text and measurements, independent of model responses."""
    groups = {"platform": set(), "matrix": set(), "total_tps": set(), "latency_s": set(), 512: set(), 2048: set()}
    medians = {512: set(), 2048: set()}
    for owner, item in entries.items():
        for i, part in enumerate(item["fragments"]):
            key = owner, i
            if item["name"].lower().endswith((".pdf", ".md", ".markdown")):
                tables = _table_rows(part)
                for target in ("platform", "matrix"):
                    if tables[target]:
                        groups[target].add(key)
            for row in part.get("records", []):
                if metric := _metric(row):
                    groups[metric].add(key)
                if ("R9700" in row["gpu"] and row["model"] == "Qwen4-35B-A3B" and row["quantization"] == "Q6_K"
                        and row["channel"] == "batched" and row["metric"] == "total_tps" and row["mode"] == "native"):
                    if row["cards"] == 4:
                        raise ValueError("负例所问四卡组合已存在")
                    if ((row["cards"], row["tg"], row["ctx"], row["concurrency"]) == (2, 128, 98304, 8)
                            and row["pp"] in medians):
                        groups[row["pp"]].add(key)
                        medians[row["pp"]].add(row["median"])
    if (groups[512] & groups[2048] or any(len(values) > 1 for values in medians.values())
            or medians[512] & medians[2048]):
        raise ValueError("不同输入长度对应的观测无法区分")
    return groups


def _rank(scores: dict, expected: set, minimum: float) -> dict:
    """Count an ambiguous first-place tie as a miss when any winner has the wrong evidence."""
    best = max(scores.values(), default=None)
    correct = max((s for fragment, s in scores.items() if fragment in expected), default=None)
    winners = {fragment for fragment, score in scores.items() if score == best}
    accepted = best is not None and best >= minimum
    first = bool(winners) and winners <= expected
    return {"candidates": len(scores), "best": best, "ties": len(winners), "rawTop1": first,
            "firstRelevantRank": None if correct is None else 1 + sum(s > correct for s in scores.values()),
            "firstRelevantScore": correct, "accepted": accepted, "top1": first and accepted}


def _evaluate(entries: dict, settings: EmbeddingSettings, plans: dict, indexes: dict) -> dict:
    result = {kind: {"positives": 0, "rawTop1": 0, "top1": 0, "scopedTop1": 0, "negatives": 0,
                     "falseRecall": 0, "scopedFalseRecall": 0, "cases": []} for kind in plans}
    groups = _expected(entries)
    for case in _CASES:
        expected = groups.get(case.target, set())
        if case.target is not None and not expected:
            for channel in result.values():
                channel["cases"].append({"name": case.name, "group": case.group, "query": case.question,
                                         "expected": 0, "result": "notApproved"})
            continue
        query = _normalise(case.question)
        selection = knowledge._Selection.parse(query, entries)
        eligible = {key for key, entry in entries.items() if selection.eligible(entry)}
        prompt = retrieval.query_prompt(case.question, settings)
        # An inference failure must abort the measurement, not pass a negative example.
        vector, = embedding_client.request_embeddings(settings, [prompt], timeout=2)
        hint = knowledge_vectors.language_prompt(case.question, settings)
        expanded = embedding_client.request_embeddings(settings, [hint], timeout=2)[0] if hint else None
        for kind, plan in plans.items():
            scores = {}
            for key, score in retrieval.vector_scores(vector, indexes[kind], indexes[kind]).items():
                for owner in plan.owners[key]:
                    scores[owner] = max(score, scores.get(owner, -1))
            gated = {key: s for key, s in scores.items() if key[0] in eligible}
            raw = _rank(scores, expected, settings.min_similarity)
            scoped = _rank(gated, expected, settings.min_similarity)
            row = {"name": case.name, "group": case.group, "query": case.question, "expected": len(expected),
                   "unfiltered": raw, "scoped": scoped}
            if expanded is not None:
                hinted = {}
                for key, score in retrieval.vector_scores(expanded, indexes[kind], indexes[kind]).items():
                    for owner in plan.owners[key]:
                        if owner[0] in eligible:
                            hinted[owner] = max(score, hinted.get(owner, -1))
                # Keep this diagnostic separate from raw scores. Runtime also
                # requires a second independent view of the same fragment.
                row["withLanguageHint"] = _rank(hinted, expected, settings.min_similarity)
            if case.group == "disjoint":
                terms = knowledge._terms(query)
                words = {w for text in plan.target.prompts.values() for w in knowledge._terms(_normalise(text))}
                row["sharedTerms"] = sorted(terms & words)
            channel = result[kind]
            channel["cases"].append(row)
            if expected:
                channel["positives"] += 1
                channel["rawTop1"] += raw["rawTop1"]
                channel["top1"] += raw["top1"]
                channel["scopedTop1"] += scoped["top1"]
            else:
                channel["negatives"] += 1
                channel["falseRecall"] += raw["accepted"]
                channel["scopedFalseRecall"] += scoped["accepted"]
    return result


def measure(db: Path, gateway: str) -> dict:
    db = Path(db).absolute()
    identity, settings = _instance(db, gateway)
    source = database.snapshot(db)
    entries, revision = source.knowledge, source.head.revision
    if (len(entries) != 97 or len({item["dataset"] for item in entries.values()}) != 1
            or sum(item["name"].lower().endswith(".png") for item in entries.values()) != 96):
        raise ValueError("召回题组要求独立的 97 件性能资料库")
    understood = sum(e.get("state") == "ready" for e in entries.values())
    if understood != len(entries):
        raise RuntimeError(f"理解副本尚未就绪，已完成 {understood}/{len(entries)} 件")
    path = knowledge_vectors.cache_path(db)
    stamp = vector_store.stamp(path)
    from tests import pixel_permissions

    permits = pixel_permissions.current(db, revision)
    plans, indexes = {}, {}
    for kind in knowledge_vectors.CHANNELS:
        plan = knowledge_vectors.plan(revision, entries, settings, (kind,), permits=permits)
        rows = knowledge_vectors._read(path, plan.target, monotonic() + 5)
        if not rows or rows.keys() != plan.target.prompts.keys() or (kind == "image" and not settings.vision):
            raise RuntimeError(f"{kind} 索引未就绪，已找到 {len(rows)}/{len(plan.target.prompts)} 个向量")
        plans[kind], indexes[kind] = plan, rows
    result = _evaluate(entries, settings, plans, indexes)
    if (database.head(db).revision != revision or permits != pixel_permissions.current(db, revision)
            or stamp != vector_store.stamp(path)
            or (identity, settings) != _instance(db, gateway)):
        raise RuntimeError("核验期间实例、模型或资料版本已变化，结果无效")
    return {"version": source.head.active, "epoch": source.head.epoch, "threshold": settings.min_similarity,
            "understood": understood, "citable": sum(_citable(e["fragments"]) for e in entries.values()),
            "vectors": {key: len(rows) for key, rows in indexes.items()}, "channels": result}
