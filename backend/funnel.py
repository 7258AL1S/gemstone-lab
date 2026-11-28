"""Opt-in safeguards for the exact public Tailscale Funnel hostname."""
from collections import deque
from ipaddress import ip_address
from time import monotonic

from starlette.datastructures import Headers
from starlette.responses import JSONResponse


class FunnelMiddleware:
    def __init__(self, app, hostname, per_client=12, total=40):
        self.app = app
        self.hostname = hostname
        self.per_client = per_client
        self.total = total
        self.recent = deque()

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if headers.get('host', '').partition(':')[0] != self.hostname:
            return await self.app(scope, receive, send)

        # The origin must only trust forwarded client information from its
        # local Tailscale reverse proxy. LAN peers cannot use the public vhost.
        peer = scope.get('client')
        if not peer or peer[0] != '127.0.0.1':
            return await JSONResponse({'detail': 'Forbidden'}, status_code=403)(scope, receive, send)
        path, method = scope['path'], scope['method']
        if method == 'POST' and path == '/api/predict':
            try:
                client = ip_address(headers.get('x-forwarded-for', ''))
            except ValueError:
                client = None
            now = monotonic()
            while self.recent and self.recent[0][0] <= now - 60:
                self.recent.popleft()
            if len(self.recent) >= self.total or sum(p == client for _, p in self.recent) >= self.per_client:
                response = JSONResponse({'detail': '请求太频繁，请稍后再试。'}, status_code=429,
                                        headers={'Retry-After': '60'})
                return await response(scope, receive, send)
            self.recent.append((now, client))
            scope = dict(scope, **{'gemstone.public_funnel': True})
        elif not (method in {'GET', 'HEAD'} and (
            path in {'/', '/gem.svg', '/api/health', '/api/model', '/api/classes', '/api/examples'}
            or path.startswith(('/api/examples/images/', '/assets/'))
        )):
            return await JSONResponse({'detail': 'Not Found'}, status_code=404)(scope, receive, send)
        return await self.app(scope, receive, send)
