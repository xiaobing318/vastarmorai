"""HTTP endpoint rules shared by the launcher and both standalone MCP servers."""
from __future__ import annotations

import ipaddress
import re
import sys
from urllib.parse import urlsplit

import idna


def positive_timeout(value: object, field: str) -> float:
    # math.isfinite() converts large JSON integers to float before checking and may overflow.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= sys.float_info.max:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def http_origin(value: str, field: str) -> str:
    """Serialize an explicit HTTP(S) origin as sent by a browser."""
    try:
        # urlsplit strips tabs and newlines and discards empty query/fragment delimiters.
        if re.search(r"[\s\x00-\x1f\x7f\\?#%*@]", value):
            raise ValueError
        url = urlsplit(value)
        host, port = url.hostname, url.port
        if (url.scheme not in {"http", "https"} or not host or url.path not in {"", "/"}
                or url.netloc.endswith(":")):
            raise ValueError
        if url.netloc.startswith("["):
            address = ipaddress.IPv6Address(host)
            compressed = address.compressed
            if address.ipv4_mapped is not None:
                # Python 3.14 prints dotted IPv4 here, whereas browsers use hex.
                mapped = int(address.ipv4_mapped)
                compressed = f"::ffff:{mapped >> 16:x}:{mapped & 0xffff:x}"
            host = f"[{compressed}]"
        else:
            host = idna.encode(host, uts46=True, std3_rules=True).decode("ascii")
            # Browsers reinterpret numeric endings, including abbreviated, octal and hex IPv4.
            # Accept only unambiguous dotted-decimal addresses in this case.
            name = host.removesuffix(".")
            if re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]*)", name.rsplit(".", 1)[-1]):
                host = str(ipaddress.IPv4Address(name))
    except ValueError:
        raise ValueError(f"{field} must be an explicit HTTP(S) origin without credentials, path, query or fragment") from None
    if port is not None and port != {"http": 80, "https": 443}[url.scheme]:
        host = f"{host}:{port}"
    return f"{url.scheme}://{host}"


def static_route(value: str, field: str) -> str:
    """Keep the advertised URL and the literal ASGI route identical."""
    if (not value.startswith("/") or re.search(r"[\s\x00-\x1f\x7f\\?#%{}]", value)
            or any(part in {".", ".."} for part in value.split("/"))):
        raise ValueError(f"{field} must be a static HTTP path")
    return "/" + value.strip("/")
