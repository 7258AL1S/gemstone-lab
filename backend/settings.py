import json
import os
import re
from ipaddress import IPv4Interface, IPv4Network
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "CNN_Model"
EXAMPLES_DIR = ROOT / "examples"
MAX_FILE_BYTES = 8 * 1024**2
MAX_REQUEST_BYTES = MAX_FILE_BYTES + 32 * 1024  # multipart overhead
MAX_EDGE = 6000
MAX_PIXELS = 20_000_000
FORMATS = ("JPEG", "PNG", "WEBP")
ARCHITECTURES = {"resnext50_32x4d": "ResNeXt50-32×4d"}


PRIVATE_LANS = tuple(IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


def lan_interface():
    value = os.environ.get("GEMSTONE_LAN_CIDR", "").strip()
    if not value:
        return None
    address, slash, prefix = value.partition("/")
    if not slash or not prefix.isdecimal():
        raise ValueError("GEMSTONE_LAN_CIDR must be a Wi-Fi IPv4 address/prefix (e.g. 192.168.1.31/24)")
    interface = IPv4Interface(f"{address}/{prefix}")
    if not any(interface.network.subnet_of(lan) for lan in PRIVATE_LANS):
        raise ValueError("GEMSTONE_LAN_CIDR must be within a private IPv4 range")
    return interface


def funnel_host():
    host = os.environ.get("GEMSTONE_FUNNEL_HOST", "").strip().lower()
    if host and not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.ts\.net", host):
        raise ValueError("GEMSTONE_FUNNEL_HOST must be the exact Tailscale device hostname")
    return host


def trusted_hosts():
    hosts = ["127.0.0.1", "localhost", "testserver"]
    interface = lan_interface()
    if interface is not None:
        hosts.append(str(interface.ip))
    host = funnel_host()
    if host:
        hosts.append(host)
    return hosts


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def requested_device():
    device = os.environ.get("GEMSTONE_DEVICE", "gpu:0").strip().lower()
    if not re.fullmatch(r"(?:cpu|gpu:[0-9]+)", device):
        raise ValueError("GEMSTONE_DEVICE must be cpu or gpu:<index> (e.g. gpu:0)")
    return device


def example_catalog(labels):
    entries = read_json(EXAMPLES_DIR / "manifest.json")
    catalog = {}
    for entry in entries:
        name = entry["name"]
        if (not re.fullmatch(r"[a-z0-9-]+\.jpg", name) or name in catalog
                or entry["class_name"] not in labels or not (EXAMPLES_DIR / name).is_file()):
            raise ValueError(f"Invalid example manifest entry: {entry!r}")
        catalog[name] = {"id": name.removesuffix(".jpg"), "name": name,
                         "class_name": entry["class_name"], "url": f"/api/examples/images/{name}"}
    return catalog
