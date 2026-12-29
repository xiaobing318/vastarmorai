"""Product listings, driver responses and packaged source images."""
from __future__ import annotations

from io import BytesIO
from zipfile import ZipFile

from vastarmorai_service_manager.materials_sync.adapters import parse_page
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN
from vastarmorai_service_manager.materials_sync.verification import verify, visible


def document(body: str, title: str = "瀚铠") -> bytes:
    return f"<html><head><title>{title}-瀚铠 VASTARMOR</title></head><body>{body}</body></html>".encode()


def parse(path: str, body: str, title: str = "瀚铠"):
    raw = document(body, title)
    page = parse_page(ORIGIN + path, raw)
    official = visible(raw)
    for record in page.records:
        verify(record, official)
    return page


def pairs(rows: list[tuple[str, str]], label: str, element: str = "li") -> str:
    return "".join(f'<{element}><div class="name">{name}</div><div class="{label}">{value}</div></{element}>'
                   for name, value in rows)


MODEL = "AH-9070XT16TVCC5BR8NJ"
PRODUCT = "/superAlloy/product35-2.html"
OVERVIEW = [("型　　号：", MODEL), ("显存配置：", "16 GB")]
DETAIL = [
    ("系统类型：", "64位"), ("更新时间：", "2025-08"), ("软体语言：", "中/英"),
    ("文件大小：", "874MB"), ("软件描述：", "Adrenalin 25.8.1"),
]
SPECS = [("显存大小", "16GB"), ("显卡尺寸", "300*130*42mm（不含挡片）"), ("建议电源", "750W以上")]
CARD = f"""
<div class="Pro-info-one">
  <img src="/static/upload/a.jpg"><img data-src="/static/upload/b.jpg">
  <div class="Pro_con"><div class="tit_shell"><div>VASTARMOR</div><div>RX 9070 XT</div></div>
    <div class="introd"><ul>{pairs(OVERVIEW, "wz")}</ul></div></div>
</div>
<div class="Pro-info-two">
  <div class="Tab_onc_one"><p>负载小于<span>50</span>W 时</p><p>不支持此功能</p>
    <img srcset="/static/upload/c.webp 1x, /static/upload/d.webp 2x">
    <img data-original="/static/upload/b.jpg">
    <img src="https://other.example/photo.png"></div>
  <div class="Tab_onc_two"><ul>{pairs(SPECS, "txt")}</ul></div>
  <div class="Tab_onc_three">
    <div class="ol"><div class="name">产品图片</div><a href="/static/upload/a.zip">下载</a></div>
    <div class="ol"><div class="name">产品参数</div><a href="/static/upload/a.xlsx">下载</a></div>
    <div class="item">
      <div class="but"><a href="https://www.amd.com/">Win11</a></div>
      <div class="drive_box"><ul>{pairs(DETAIL, "tx")}</ul></div>
    </div>
  </div>
</div>
"""


def driver(model: str, buttons: list[str], dates: str, sizes: str, descriptions: str) -> str:
    rows = [("型号", model), ("更新时间", dates), ("软体语言", "中/英"),
            ("文件大小", sizes), ("软件描述", descriptions)]
    links = "".join(f'<a href="https://www.amd.com/">{title}</a>' for title in buttons)
    return f"""
    <div class="download-list"><div class="item">
      <div class="tit">RX 9070 XT</div><dl>{pairs(rows, "wz", "dd")}</dl>
      <div class="but">{links}</div>
    </div></div>"""


def pagination(name: str) -> str:
    return f"""<div class="Pages"><a class="page-num page-num-current" href="/{name}/">1</a>
        <a class="page-num" href="/{name}_2/">2</a><a href="/{name}_2/">&gt;</a></div>"""


def package(*entries):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as out:
        for name, data in entries:
            out.writestr(name, data)
    return buffer.getvalue()
