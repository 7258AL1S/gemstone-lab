import unittest
from ipaddress import IPv4Network
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.lan import LanOnlyMiddleware
from backend.settings import lan_interface, trusted_hosts


class LanTests(unittest.TestCase):
    def test_exact_host_is_opt_in(self):
        with patch.dict('os.environ', {'GEMSTONE_LAN_CIDR': ''}):
            self.assertIsNone(lan_interface())
            self.assertEqual(trusted_hosts(), ['127.0.0.1', 'localhost', 'testserver'])
        with patch.dict('os.environ', {'GEMSTONE_LAN_CIDR': '192.168.1.31/24'}):
            self.assertEqual(str(lan_interface().network), '192.168.1.0/24')
            self.assertEqual(trusted_hosts()[-1], '192.168.1.31')

    def test_rejects_wildcard_public_ipv6_and_overbroad_network(self):
        for value in ('0.0.0.0/0', '8.8.8.8/24', '::1/128', '192.168.1.31/8', '192.168.1.31'):
            with self.subTest(value=value), patch.dict('os.environ', {'GEMSTONE_LAN_CIDR': value}):
                with self.assertRaises(ValueError):
                    lan_interface()

    def test_only_socket_peers_on_loopback_or_wifi_subnet_are_allowed(self):
        api = FastAPI()

        @api.get('/')
        def home():
            return {'ok': True}

        app = LanOnlyMiddleware(api, IPv4Network('192.168.1.0/24'))
        for peer, status in [('127.0.0.1', 200), ('192.168.1.50', 200),
                             ('192.168.2.50', 403), ('100.78.8.98', 403), ('8.8.8.8', 403)]:
            with self.subTest(peer=peer), TestClient(app, client=(peer, 50000)) as client:
                result = client.get('/', headers={'X-Forwarded-For': '192.168.1.50'})
                self.assertEqual(result.status_code, status)
