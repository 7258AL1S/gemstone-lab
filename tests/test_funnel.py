import unittest
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.funnel import FunnelMiddleware
from backend.settings import trusted_hosts

HOST = 'demo-example.tail00000.ts.net'


class FunnelTests(unittest.TestCase):
    def app(self, rate=2, global_rate=3):
        api = FastAPI()

        @api.get('/')
        @api.get('/docs')
        def home():
            return {'ok': True}

        @api.post('/api/predict')
        def predict(request: Request):
            return {'public': request.scope.get('gemstone.public_funnel', False)}

        return FunnelMiddleware(api, HOST, per_client=rate, total=global_rate)

    def test_passes_only_exact_hostname_to_host_allowlist(self):
        with patch.dict('os.environ', {'GEMSTONE_FUNNEL_HOST': HOST, 'GEMSTONE_LAN_CIDR': ''}):
            self.assertIn(HOST, trusted_hosts())
            self.assertNotIn('*', trusted_hosts())
        with patch.dict('os.environ', {'GEMSTONE_FUNNEL_HOST': '*.ts.net'}):
            with self.assertRaises(ValueError):
                trusted_hosts()

    def test_public_allowlist_and_loopback_only(self):
        app = self.app()
        with TestClient(app, base_url=f'https://{HOST}', client=('127.0.0.1', 1234)) as client:
            self.assertEqual(client.get('/').status_code, 200)
            self.assertEqual(client.get('/docs').status_code, 404)
            self.assertEqual(client.post('/api/predict').json(), {'public': True})
        with TestClient(app, base_url=f'https://{HOST}', client=('192.168.1.5', 1234)) as client:
            self.assertEqual(client.get('/').status_code, 403)
        with TestClient(app, base_url='http://192.168.1.31', client=('192.168.1.5', 1234)) as client:
            self.assertEqual(client.get('/docs').status_code, 200)
            self.assertEqual(client.post('/api/predict').json(), {'public': False})

    def test_global_limit_and_per_ip_limit(self):
        with TestClient(self.app(), base_url=f'https://{HOST}', client=('127.0.0.1', 1234)) as client:
            def predict(peer):
                return client.post('/api/predict', headers={'X-Forwarded-For': peer})

            self.assertEqual(predict('192.0.2.1').status_code, 200)
            self.assertEqual(predict('192.0.2.1').status_code, 200)
            limited = predict('192.0.2.1')
            self.assertEqual(limited.status_code, 429)
            self.assertIn('Retry-After', limited.headers)
            self.assertEqual(predict('192.0.2.2').status_code, 200)
            self.assertEqual(predict('192.0.2.3').status_code, 429)
