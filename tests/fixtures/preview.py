"""Synthetic shapes with an unambiguous left and right orientation."""
import pytest

from tests.fixtures.manual_store import _request

from vastarmorai_service_manager.materials_sync import knowledge_images


_SHARED = "图中可见蓝色圆形和红色方块"
_LEFT = "蓝色圆形位于红色方块的左侧"


def _image(repo, owner, relation):
    gui = pytest.importorskip("PySide6.QtGui")
    image = gui.QImage(144, 72, gui.QImage.Format.Format_RGB32)
    image.fill(0xFFFFFF)
    circle, square = (8, 80) if relation == _LEFT else (80, 8)
    with gui.QPainter(image) as painter:
        painter.setBrush(gui.QColor("blue"))
        painter.drawEllipse(circle, 8, 56, 56)
        painter.fillRect(square, 8, 56, 56, gui.QColor("red"))
    item = _request(repo, identifier=owner, data=knowledge_images.png_bytes(image))
    item.update(name=f"private-{owner}.png", related={}, fragments=[{
        "location": "图片 总览", "visual": True, "text": "", "summary": "未核准的补充说明",
        "facts": [], "approved": [], "pending": [], "observations": [_SHARED, relation],
        "observationModel": "visual-model",
    }])
    return item
