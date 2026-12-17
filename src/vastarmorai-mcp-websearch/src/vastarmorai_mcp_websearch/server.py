from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from importlib.resources import files

from jsonschema import Draft7Validator
from mcp import McpError, types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from vastarmorai_mcp_runtime.icons import svg_icon
from vastarmorai_mcp_runtime.sessions import DeletedSessionCleanup

from . import __version__
from .config import WebConfig, selected_key
from .network import WebError
from .references import read_reference_block
from .service import WebService

LOG = logging.getLogger(__name__)


def _result(payload: dict, *, error: bool = False) -> types.ServerResult:
    return types.ServerResult(types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))],
        structuredContent=payload, isError=error,
    ))


def _arguments(validator: Draft7Validator, arguments: dict) -> dict:
    error = next(validator.iter_errors(arguments), None)
    if error:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        if error.validator == "required":
            missing = ", ".join(key for key in error.validator_value if key not in error.instance)
            detail = f"Missing required fields: {missing}."
        elif error.validator == "additionalProperties":
            allowed = ", ".join(error.schema["properties"])
            detail = f"Accepted fields: {allowed}." if allowed else "Pass an empty object ({})."
        elif error.validator == "oneOf" and validator.schema.get("title") == "web_open":
            detail = "Provide exactly one of url (new page) and page_id (cached page)."
        else:
            detail = error.schema.get("description", str(error.validator))
        raise WebError("invalid_argument", f"Invalid arguments at {path}. {detail}")
    # JSON Schema integers include exact floats. Provide Python integers to slice operations.
    normalized = dict(arguments)
    for name, value in arguments.items():
        if validator.schema["properties"][name].get("type") == "integer":
            normalized[name] = int(value)
        for item in value if isinstance(value, list) else (value,):
            if isinstance(item, str) and any(0xD800 <= ord(c) <= 0xDFFF for c in item):
                raise WebError("invalid_argument", f"Invalid Unicode in {name}.")
    return normalized


def create_app(config: WebConfig) -> Starlette:
    contracts = files(__package__).joinpath("contracts")
    registry = json.loads(contracts.joinpath("tools.json").read_text(encoding="utf-8"))
    references = read_reference_block(config.references_file)
    tools = []
    validators = {}
    for definition in registry["tools"]:
        name = definition["name"]
        # Some clients forward only the individual tool descriptions.
        definition["description"] = registry["safety"] + definition["description"]
        if name == "web_search":
            definition["description"] += references
        schema = json.loads(contracts.joinpath(f"{name}.schema.json").read_text(encoding="utf-8"))
        tools.append(types.Tool(**definition, inputSchema=schema))
        validators[name] = Draft7Validator(schema)
    service = WebService(config.provider, selected_key, auto_engine_order=config.auto_engine_order,
                         fallback_to_free=config.fallback_to_free)

    @asynccontextmanager
    async def session_lifespan(_: Server):
        # SDK creates this context once per accepted transport/session and disposes
        # it both on explicit DELETE and on idle expiry. No client-supplied owner.
        owner = object()
        try:
            yield owner
        finally:
            service.close_session(owner)

    mcp = Server(
        config.server.name, version=__version__, instructions=registry["safety"] + registry["instructions"],
        lifespan=session_lifespan,
        icons=[svg_icon(files(__package__).joinpath("assets", "icon.svg").read_bytes())],
    )

    @mcp.list_tools()
    async def list_tools() -> list[types.Tool]:
        return tools

    async def call_tool(request: types.CallToolRequest) -> types.ServerResult:
        started_at = asyncio.get_running_loop().time()
        name = request.params.name
        if name not in validators:
            raise McpError(types.ErrorData(code=types.INVALID_PARAMS, message="Unknown tool."))
        try:
            args = _arguments(validators[name], request.params.arguments or {})
            return _result(await service.call(mcp.request_context.lifespan_context, name, args, started_at=started_at))
        except WebError as error:
            return _result({"error": {
                "code": error.code, "message": error.message, "retryable": error.retryable,
            }}, error=True)
        except Exception as error:
            LOG.error("Web tool %s failed (%s)", name, type(error).__name__)
            return _result({"error": {
                "code": "internal_error", "message": "The tool could not complete the request.", "retryable": False,
            }}, error=True)

    # The convenience decorator flattens MCP errors into plain text. Register this
    # handler directly to preserve v1 structured errors and JSON-RPC unknown-tool errors.
    mcp.request_handlers[types.CallToolRequest] = call_tool
    manager = StreamableHTTPSessionManager(
        app=mcp, json_response=True, max_request_body_size=1024 * 1024,
        session_idle_timeout=config.server.session_idle_timeout_seconds,
        security_settings=TransportSecuritySettings(
            enable_dns_rebinding_protection=True, allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
            allowed_origins=list(config.server.allowed_origins),
        ),
    )

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({
            "status": "ok", "name": config.server.name, "serverVersion": __version__,
            "protocolVersion": config.protocol_version,
        })

    @asynccontextmanager
    async def lifespan(_: Starlette):
        async with manager.run():
            yield

    app = Starlette(routes=[
        Route(config.server.mcp_path, endpoint=manager.asgi_app, methods=["GET", "POST", "DELETE"]),
        Route(config.server.health_path, endpoint=health, methods=["GET"]),
    ], lifespan=lifespan)
    app.add_middleware(DeletedSessionCleanup, manager=manager)
    return app
