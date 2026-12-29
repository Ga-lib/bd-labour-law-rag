"""Remote (Streamable HTTP) transport for the MCP server, mounted at /mcp on the web app.

Public-server protections: per-client and daily request limits, a small request body
limit, Host/Origin checks, and stateless JSON responses so no session memory builds up.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

MAX_BODY_BYTES = 16 * 1024


class RateLimited:
    def __init__(self, app: ASGIApp, check, client_id):
        self.app, self.check, self.client_id = app, check, client_id

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if reason := self.check(self.client_id(Request(scope))):
            response = JSONResponse({"detail": reason}, status_code=429)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def mcp_route(server: MCPServer, hostname: str | None, check, client_id) -> Route:
    """Build the /mcp route. The caller must run `server.session_manager.run()` for its
    lifetime."""
    hosts = ["localhost", "127.0.0.1", "localhost:*", "127.0.0.1:*"]
    origins = ["http://localhost:*", "http://127.0.0.1:*"]
    if hostname:
        hosts.append(hostname)
        origins.append(f"https://{hostname}")
    app = server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        max_request_body_size=MAX_BODY_BYTES,
        transport_security=TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins),
    )
    return Route("/mcp", RateLimited(app.routes[0].app, check, client_id))
