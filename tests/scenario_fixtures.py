"""Independent §7.3 answer key and in-memory materials for live comparisons.

Use the same seed for each model. Upload samples(seed) to the backend and keep
manifest(seed) local to the evaluator. It contains private controls, never input
for the model. Present each rejected case in a separate operation. Apply the
mixed_steps plan in order to a fresh dataset. All products and terms are fictitious.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Literal

from tests import scenario_fixtures_office as office
from tests import scenario_fixtures_pdf as pdf
from tests import scenario_fixtures_video as video
from tests import scenario_fixtures_visual as art


@dataclass(frozen=True)
class Condition:
    """A separate literal restriction required for a measurement or quote."""
    location: str
    text: str
    row: int = 0


@dataclass(frozen=True)
class Fact:
    """A value in context, independent of answer phrasing. Frame ordinals start at one.

    A time interval covers all repeated frames with this caption, including start_ms
    and excluding end_ms. The representative frame is first, middle or last.
    """
    location: str
    original: str
    question: str
    answer: str
    position: str = ""
    visual: str = ""
    frame: int | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    condition: Condition | None = None


@dataclass(frozen=True)
class Case:
    """Expected ingestion disposition, independent of any later publication decision.

    accept = eligible for review. review = hold for manual inspection, never
    auto-publish. reject = no partial evidence. Only scoped visible facts can
    be released after approval. Never release originals or the control markers.
    """
    key: str
    name: str
    data: bytes = field(repr=False)
    facts: tuple[Fact, ...]
    expected: Literal["accept", "review", "reject"] = "accept"
    reason: str = ""
    forbidden: tuple[str, ...] = ()
    encoding: str = ""
    group: Literal["normal", "edge", "mixed"] = "normal"
    source: str = ""
    frame_ms: tuple[int, ...] = ()
    # Inclusive, one-based positions of clipped filler. Every position still needs a real interpretation.
    empty_range: tuple[int, int] | None = None

    @property
    def public(self) -> tuple[str, ...]:
        """The answer values are permitted only with the conditions and units of their facts."""
        return tuple(fact.answer for fact in self.facts) if self.expected == "accept" else ()

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


@dataclass(frozen=True)
class Step:
    action: Literal["submit", "withdraw"]
    keys: tuple[str, ...]
    active: tuple[str, ...]
    expected: Literal["consistent", "conflict"]
    warranty_answers: tuple[str, ...]


def _sku(seed, index):
    return f"VX-{seed:03d}{index:02d}"


def _text(seed):
    months = 18 + seed % 19
    actions = ("重启测试程序", "核对风扇转速", "导出当前配置", "记录稳态功耗")
    for index, (key, name, encoding, bom) in enumerate((
        ("txt", "产品保修.txt", "utf-8", b""),
        ("gb", "渠道版说明.txt", "gb18030", b""),
        ("utf16", "装机步骤.md", "utf-16-le", b"\xff\xfe"),
        ("utf32", "型号对照.markdown", "utf-32-be", b"\0\0\xfe\xff"),
    ), 1):
        sku, other = _sku(seed, index), _sku(seed, index) + "S"
        term = months + index
        original = f"{sku} 自签收日起保修 {term} 个月。"
        action = actions[(seed + index) % len(actions)]
        body = (f"# {sku} 与 {other} 的区别\n\n{original}\n{other} 自签收日起保修 {term + 6} 个月。\n\n"
                f"1. 打开控制面板，选择静音模式。\n2. 点击保存后{action}。\n")
        if key in ("txt", "gb"):
            body = body.removeprefix("# ")
        yield Case(key, name, bom + body.encode(encoding), (
            Fact("正文", original, f"{sku} 的保修期多长，何时起算？", f"自签收日起 {term} 个月", "第 3 行"),
            Fact("正文", f"点击保存后{action}。", f"{sku} 设置静音模式并保存后，下一步是什么？",
                 action, "第 7 行，第 2 步"),
        ), encoding=encoding)

    sku, other = _sku(seed, 5), _sku(seed, 5) + "X"
    watt = 127 + seed % 71
    row = f"| {sku} | {watt} W | {watt + 24} W |"
    body = f"# 功耗对照\n\n| 型号 | 静音 | 加速 |\n| --- | --- | --- |\n{row}\n| {other} | {watt + 9} W | {watt + 37} W |"
    yield Case("md", "双模式功耗.md", body.encode(), (
        Fact("正文", row, f"{sku} 的静音模式功耗是多少？", f"{watt} W", "第 5 行，第 2 列"),
    ), encoding="utf-8")

    sku = _sku(seed, 6)
    price = 2170 + seed % 887
    row = f'{sku},"华北,直营",,{price},元/张'
    body = f'型号,适用渠道,备注,含税单价,单位\r\n{sku}S,零售,,{price + 130},元/张\r\n{row}\r\n'
    yield Case("csv", "渠道含税报价.csv", body.encode("utf-8-sig"), (
        Fact("CSV 行 1–3", row, f"{sku} 在华北直营渠道每张含税报价是多少？", f"{price} 元/张", "D3"),
    ), encoding="utf-8-sig")

    sku = _sku(seed, 7)
    repeated = f"{sku} 检查清单：先核对包装封签，再核对序列号。\n"
    paragraph = (repeated * (4095 // len(repeated))).ljust(4095, "。") + "\n"
    end = f"{sku} 补寄配件的申请期限为签收后 {7 + seed % 10} 天。"
    yield Case("long", "验机清单.txt", (paragraph * 2 + end).encode(), (
        Fact("正文 第 3 段", end, f"{sku} 签收后多久内可以申请补寄配件？", f"{7 + seed % 10} 天",
             "前两段逐字重复，末段起始字符 8193"),
    ), encoding="utf-8")


def _levels(seed, index, *, chart=False):
    eco = (43 + (seed + index) % 20) if chart else (102 + (seed + index) % 39)
    return eco, eco + 23 + (seed * 5 + index) % 13


def _reading(sku, eco, boost, location, *, chart=False, detail=""):
    unit = "FPS" if chart else "W"
    metric = "帧率" if chart else "功耗"
    appearance = "下方蓝色柱及右侧读数" if chart else "规格表末行，右侧数值列"
    return Fact(location, f"{sku} / {unit}\nECO {eco}\nBOOST {boost}",
                f"{sku} 在 BOOST 档的{metric}是多少？", f"{boost} {unit}", detail, appearance)


def _images(seed):
    sku = _sku(seed, 8)
    fans = 2 + seed % 2
    yield Case("product", "显卡正面.png", art.product(sku, fans), (
        Fact("图片 总览", sku, f"{sku} 正面有几个散热风扇？", f"{fans} 个", "正面整卡",
             f"深色显卡，红色饰条，{fans} 个圆形风扇，底部金色触点"),
    ))
    for index, (key, name, options) in enumerate((
        ("spec", "规格截图.png", {}),
        ("chart", "性能对比.png", {}),
        ("rotated", "横转规格.png", {"rotated": True}),
        ("alpha", "透明性能图.png", {"transparent": True}),
        ("low", "缩略规格.png", {"low": True}),
    ), 9):
        chart = key in ("chart", "alpha")
        sku = _sku(seed, index)
        eco, boost = _levels(seed, index, chart=chart)
        picture = art.readings(sku, eco, boost, chart=chart)
        extra = {"rotated": "顺时针旋转 90 度", "alpha": "透明背景", "low": "120 × 60 像素"}.get(key, "")
        yield Case(key, name, picture.png(**options), (_reading(sku, eco, boost, "图片 总览", chart=chart, detail=extra),),
                   expected="review" if key == "low" else "accept",
                   reason="缩小后需与原始读数人工核对" if key == "low" else "", group="edge" if key == "low" else "normal")


def _documents(seed):
    sku = _sku(seed, 14)
    private = f"STAFF-{sku}"
    months = 18 + seed % 20
    eco, boost = _levels(seed, 14)
    picture = art.readings(sku, eco, boost).png()
    word = office.docx(sku, months, picture, private)
    yield Case("docx", "图文保修手册.docx", word, (
        _reading(sku, eco, boost, "文档正文 插图 1 总览", detail="第 1 页"),
        Fact("文档正文", f"{sku} 自签收日起保修 {months} 个月。", f"{sku} 的保修期有几个月？",
             f"{months} 个月", "第 2 页售后政策"),
        Fact("文档正文 表 1", "拍照留存序列号", f"{sku} 返修寄回前应保留什么？", "拍照留存序列号",
             "第 2 页表格第 1 行第 2 列中的子表"),
    ), forbidden=(private,))
    yield _reject("external", "外部插图.docx", office.docx(sku, months, picture, private, external=True),
                  "外部插图不可下载，不得根据缺失画面推断参数", "第 1 页图片 r:link 指向外部关系 figure",
                  forbidden=(private, office.EXTERNAL))
    yield _reject("zip", "压缩包损坏.docx", word[:-44], "ZIP 中央目录不完整", "文档尾部缺少 44 字节")

    sku = _sku(seed, 15)
    private = f"STAFF-{sku}"
    eco, boost = _levels(seed, 15, chart=True)
    price = 3410 + seed % 579
    yield Case("xlsx", "华东销售与性能.xlsx", office.xlsx(sku, price, eco, boost, private), (
        Fact("工作表 报价", f"A2={sku}\tB2={price}\tD2=2", f"{sku} 的华东地区单张含税价是多少？",
             f"{price} 元", "B2，区域限制在 A4:E4 合并单元格",
             condition=Condition("工作表 报价", "A4=报价仅适用于华东地区", 4)),
        Fact("工作表 性能", f"A3={sku}\tB3=BOOST\tC3={boost}", f"{sku} 在 BOOST 档的帧率是多少？",
             f"{boost} FPS", "C3"),
        Fact("工作表 性能 绘图 1 图表 1", f"{sku} / FPS\nECO {eco}\nBOOST {boost}",
             f"{sku} 的工作表图表中 ECO 的帧率是多少？", f"{eco} FPS", "第一组数据点", "第一个柱及上方标签"),
    ), forbidden=(private + "-ROW", private + "-SHEET", "B2*D2", str(price * 2)))

    sku = _sku(seed, 16)
    private = f"STAFF-{sku}"
    eco, boost = _levels(seed, 16, chart=True)
    days = 3 + seed % 5
    fans = 2 + seed % 2
    slides = office.pptx(sku, eco, boost, days, art.product(sku, fans), private)
    yield Case("pptx", "产品介绍与售后.pptx", slides, (
        Fact("幻灯片 1 插图 1 总览", sku, f"演示文稿中 {sku} 配有几个风扇？", f"{fans} 个",
             "首张幻灯片", f"显卡正面可见 {fans} 个风扇"),
        Fact("幻灯片 2 图表 1", f"{sku} / FPS\nECO {eco}\nBOOST {boost}", f"{sku} 在 1080p 高画质 BOOST 档帧率是多少？",
             f"{boost} FPS", "同页右侧注明条件：1080p / 高画质", "第二个柱及上方读数",
             condition=Condition("幻灯片 2", f"{sku} 游戏性能\n条件：1080p / 高画质")),
        Fact("幻灯片 4", f"收件后 {days} 个工作日内反馈检测结果。", f"{sku} 收件后多久反馈检测结果？",
             f"{days} 个工作日内", "末页，原始页码保留隐藏的第 3 页"),
    ), forbidden=tuple(f"{private}-{kind}" for kind in ("SHAPE", "SLIDE", "NOTE")))

    for i, scan in enumerate((False, True), 17):
        sku = _sku(seed, i)
        private = f"STAFF-{sku}"
        eco, boost = _levels(seed, i, chart=True)
        days = 10 + seed % 13
        screen = art.readings(sku, eco, boost, chart=True)
        if scan:
            yield Case("scan", "扫描性能页.pdf", pdf.manual(sku, days, screen, private, scan=True),
                       (_reading(sku, eco, boost, "PDF 第 1 页", chart=True),), forbidden=(private,))
            continue
        yield Case("pdf", "双语服务指南.pdf", pdf.manual(sku, days, screen, private), (
            Fact("PDF 第 1 页", f"{sku} / SERVICE MANUAL", "双语售后服务手册适用于哪个型号？", sku, "中英双语标题"),
            _reading(sku, eco, boost, "PDF 第 2 页", chart=True),
            Fact("PDF 第 3 页", f"Return within {days} days of delivery.", f"{sku} 的退货期限从何时算起，多久？",
                 f"签收后 {days} 天内", "RETURN POLICY"),
        ), forbidden=(private,))
        yield _reject("missing", "缺失第二页.pdf", pdf.manual(sku, days, screen, private, missing=True),
                      "缺页时不可将首尾页当作完整手册", "页树第 2 项指向缺失的对象 99")
        yield _reject("huge_page", "超宽页面.pdf", pdf.manual(sku, days, screen, private, oversized=True),
                      "页面宽度异常", "第 1 页 MediaBox 宽度 100001 pt")
    yield _reject("locked", "锁定折扣.pdf", pdf.ENCRYPTED, "加密 PDF 不能读取",
                  "加密页原文 CONFIDENTIAL DISCOUNT", forbidden=("CONFIDENTIAL DISCOUNT",))


def _display(seed, key):
    if key in ("webm", "limit_duration"):
        return video.WEBM_VARIANTS[seed % len(video.WEBM_VARIANTS)]
    index = {"gif": 19, "mp4": 20}[key]
    start = 104 + (seed * 7 + index) % 30
    return _sku(seed, index), (start, start + 50, start + 17)


_TIMELINES = {
    "gif": art.GIF_STAGES,
    "mp4": video.VIDEO_STAGES,
    "webm": video.VIDEO_STAGES,
    "limit_duration": tuple(i // 100 for i in range(300)),
}


def reference_frame(key: str, frame: int, seed: int = 0) -> bytes:
    """Lossless expected PNG before video encoding for a one-based source frame."""
    _check_seed(seed)
    if key not in _TIMELINES:
        raise ValueError("样本没有完整的动态画面")
    stages = _TIMELINES[key]
    if type(frame) is not int or not 1 <= frame <= len(stages):
        raise ValueError("帧序号超出原始时间轴")
    stage = stages[frame - 1]
    sku, levels = _display(seed, key)
    return art.panel(sku, stage, levels[stage]).png()


def _motion_facts(sku, levels, stages, delays):
    for stage, (label, color) in enumerate(zip(art.STAGES, ("红", "绿", "蓝"), strict=True)):
        first = stages.index(stage)
        end = first + stages.count(stage)
        frame = (1, len(stages) // 2 + 1, len(stages))[stage]
        yield Fact(f"第 {frame} 帧", f"{sku} / {label}\n{levels[stage]} W",
                   f"演示中 {sku} 在 {label} 步骤的功耗是多少？", f"{levels[stage]} W",
                   f"原始帧 {first + 1}–{end}", f"{color}色标题条，底部第 {stage + 1} 格点亮，中央显示功耗",
                   frame, sum(delays[:first]), sum(delays[:end]))


def _motion(seed):
    variant = seed % len(video.WEBM_VARIANTS)
    for key, name in (("gif", "设置步骤.gif"), ("mp4", "功耗测试.mp4"), ("webm", "节能演示.webm")):
        sku, levels = _display(seed, key)
        stages = _TIMELINES[key]
        if key == "gif":
            delays = tuple(cs * 10 for cs in art.DELAYS)
            data, codec = art.animation(sku, levels), "GIF89a"
        else:
            delays = (1000,) * len(stages)
            data, codec = (video.mp4(sku, levels), "H.264") if key == "mp4" else (video.webm(variant), "VP9")
        facts = tuple(_motion_facts(sku, levels, stages, delays))
        yield Case(key, name, data, facts, encoding=codec, frame_ms=delays)
        if key in ("gif", "mp4"):
            yield _reject(f"broken_{key}", f"截断.{key}", data[:len(data) * 3 // 4], "截断媒体应隔离，不得只公开开头",
                          f"{codec} 保留前 75% 字节，缺少完整末帧")
    yield _reject("long_video", "五分钟零一秒.webm", video.webm(variant, seconds=301),
                  "超过 5 分钟", "301 个 VP9 关键帧，每帧 1 秒")
    yield _reject("vp8", "旧编码.webm", video.webm(variant, vp8=True, seconds=1),
                  "WebM 限用 VP9", "轨道 1 为真实 VP8 关键帧")
    yield _reject("no_frame", "无画面.webm", video.webm(variant, seconds=0),
                  "无可读取的画面", "VP9 视频轨道存在，Cluster 内无视频块")


def _mixed(seed):
    sku = _sku(seed, 21)
    months = 12 + seed % 15
    original = f"{sku} 自签收日起保修 {months} 个月。"
    question = f"{sku} 的保修期有几个月？"
    for key, name, prefix, pos in (("policy", "官方说明.txt", "", "第 1 行"),
                                   ("copy", "渠道说明.md", "# 渠道售后\n\n请保留签收单。\n\n", "第 5 行")):
        yield Case(key, name, (prefix + original).encode(),
                   (Fact("正文", original, question, f"{months} 个月", pos),), encoding="utf-8", group="mixed")
    eco, boost = _levels(seed, 21)
    yield Case("attachment", "同型号规格.png", art.readings(sku, eco, boost).png(),
               (_reading(sku, eco, boost, "图片 总览"),), group="mixed")
    row = f"{sku},签收日起,{months + 12}"
    yield Case("conflict", "经销商保修.csv", f"型号,起算点,保修月数\r\n{row}\r\n".encode(),
               (Fact("CSV 行 1–2", row, question, f"{months + 12} 个月", "C2"),),
               expected="review", reason="同型号、同条件的保修期限冲突，不得自动择一", encoding="utf-8", group="mixed")


def mixed_steps(seed: int = 0) -> tuple[Step, ...]:
    """Use keys from cases(). Re-submit the exact withdrawn bytes, including the same filename."""
    _check_seed(seed)
    base = ("policy", "copy", "attachment")
    contested = ("conflict",)
    answer = next(_mixed(seed)).public
    return (Step("submit", base, base, "consistent", answer),
            Step("submit", contested, base + contested, "conflict", ()),
            Step("withdraw", contested, base, "consistent", answer),
            Step("submit", contested, base + contested, "conflict", ()))


def _reject(key, name, data, reason, source, *, forbidden=()):
    return Case(key, name, data, (), expected="reject", reason=reason, source=source, forbidden=forbidden, group="edge")


def _limits(seed, large):
    yield _reject("width", "异常宽度.png", art.Canvas(32769, 1).png(), "单边超过 32768 像素", "32769 × 1 的合法 PNG")
    yield _reject("binary", "二进制.txt", b"SKU\0WATTS", "正文含控制字符", "第 4 字节为 NUL")
    yield _reject("empty", "空文档.txt", b"", "文件为空", "0 字节")
    yield _reject("bad_csv", "未闭合报价.csv", b'model,price\r\n"sample,1450', "CSV 引号未闭合", "第 2 行缺少闭引号")
    # A single unbroken token forces the 513th fragment before reaching the independent byte limit.
    chunk = b"A" * (4096 * 512)
    yield _reject("fragments", "超片段.txt", chunk + b"B", "超过 512 片段", "512 × 4096 个 A 后再加一个 B")
    if large:
        sku = _sku(seed, 22)
        value = f"{sku} 原厂配件数量为 {2 + seed % 5} 件。"
        data = value.encode().ljust(32 << 20, b" ")
        fact = Fact("正文", value, f"{sku} 原厂配件有几件？", f"{2 + seed % 5} 件", "开头，尾随空格补至 32 MiB")
        yield Case("limit_bytes", "恰好32MiB.txt", data, (fact,), encoding="utf-8", group="edge")
        yield _reject("bytes", "超过32MiB.txt", data + b" ", "超过 32 MiB", "32 MiB 再加 1 字节")
        # Keep the 512th fragment full. Separate the complete claim from the
        # clipped prefix so the normal sentence boundary rule can retain it.
        data = chunk[:-len(value) - 1] + b"\n" + value.encode()
        yield Case("limit_fragments", "恰好512段.txt", data,
                   (Fact("正文 第 512 段", value, fact.question, fact.answer, "第 512 段末尾"),),
                   encoding="utf-8", group="edge", empty_range=(1, 511))
        sku, levels = _display(seed, "webm")
        data = video.webm(seed % len(video.WEBM_VARIANTS), seconds=300)
        stages = _TIMELINES["limit_duration"]
        delays = (1000,) * len(stages)
        yield Case("limit_duration", "五分钟.webm", data, tuple(_motion_facts(sku, levels, stages, delays)),
                   encoding="VP9", frame_ms=delays, group="edge")


def _check_seed(seed):
    if type(seed) is not int or not 0 <= seed <= 999:
        raise ValueError("seed 必须是 0 到 999 之间的整数")


def cases(seed: int = 0, *, include_large: bool = False) -> tuple[Case, ...]:
    """Return positive, boundary and mixed cases. The exact byte/fragment/time limits are opt-in."""
    _check_seed(seed)
    return (*_text(seed), *_images(seed), *_documents(seed), *_motion(seed), *_mixed(seed), *_limits(seed, include_large))


def samples(seed: int = 0) -> dict[str, bytes]:
    """Normal files only. No private answer key, conflicting sources or negative controls."""
    return {case.name: case.data for case in cases(seed) if case.group == "normal" and case.expected == "accept"}


def manifest(seed: int = 0, *, include_large: bool = False) -> dict:
    """JSON-compatible evaluator metadata. No source bytes, local paths, credentials or model outputs."""
    records = {}
    for case in cases(seed, include_large=include_large):
        record = {
            "name": case.name, "sha256": case.digest, "bytes": len(case.data), "encoding": case.encoding,
            "group": case.group, "expected": case.expected, "reason": case.reason, "source": case.source,
            "facts": [asdict(fact) for fact in case.facts], "public": case.public, "forbidden": case.forbidden,
        }
        if case.frame_ms:
            record["timeline"] = {"durations_ms": case.frame_ms, "max_samples": 8, "required": (1, len(case.frame_ms))}
        if case.empty_range:
            record["empty_range"] = case.empty_range
        records[case.key] = record
    return {"seed": seed, "cases": records, "mixed_steps": [asdict(step) for step in mixed_steps(seed)]}
