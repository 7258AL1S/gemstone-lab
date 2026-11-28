# Gemstone Lab LAN access

**Goal:** Make the existing GPU demo available to phones on the same Wi-Fi while keeping the loopback URL and the default local-only startup.

- Test opt-in RFC 1918 configuration and peer-IP filtering, including rejection of forwarded-header spoofing.
- Use the existing FastAPI app in a single Uvicorn process with two exact IPv4 binds. Add the configured WLAN IP to the Host allowlist and turn off proxy header processing.
- Add a WLAN/profile/local-subnet firewall rule without changing profile settings. Document startup and address changes.
- Verify both listeners, LAN HTTP and a real GPU upload, and test rejection of an untrusted Host. Actual phone reachability requires a separate client.
