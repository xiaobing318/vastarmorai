from base64 import b64encode

from mcp.types import Icon


def svg_icon(content: bytes) -> Icon:
    encoded = b64encode(content).decode("ascii")
    return Icon(src=f"data:image/svg+xml;base64,{encoded}", mimeType="image/svg+xml")
