"""Opt-in LAN deployment of the existing single-worker GPU app."""
import socket
from contextlib import ExitStack
from ipaddress import IPv4Address

import uvicorn
from starlette.responses import PlainTextResponse

from .settings import lan_interface


class LanOnlyMiddleware:
    def __init__(self, app, network):
        self.app = app
        self.network = network

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            client = scope.get("client")
            try:
                peer = IPv4Address(client[0]) if client else None
            except ValueError:
                peer = None
            if peer != IPv4Address("127.0.0.1") and peer not in self.network:
                await PlainTextResponse("LAN access only", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def main():
    interface = lan_interface()
    if interface is None:
        raise SystemExit("Set GEMSTONE_LAN_CIDR to the Wi-Fi IPv4 address/prefix first.")

    from .main import app

    config = uvicorn.Config(LanOnlyMiddleware(app, interface.network), port=8000,
                            workers=1, proxy_headers=False, ws="none")
    with ExitStack() as stack:
        listeners = []
        for host in ("127.0.0.1", str(interface.ip)):
            listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind((host, config.port))
            listeners.append(listener)
        server = uvicorn.Server(config)
        print(f"Gemstone Lab: http://127.0.0.1:{config.port}/, http://{interface.ip}:{config.port}/",
              flush=True)
        server.run(sockets=listeners)
        if not server.started:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
