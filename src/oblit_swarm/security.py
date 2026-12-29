"""Security validators, SSRF/TLS guards, Ed25519 request signing, and CSV sanitization."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import secrets
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from oblit_swarm.crypto import KeyPair, verify_object

REQUEST_SIG_DOMAIN = "oblit.req.v1"

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CSV_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def validate_safe_filename(name: str, label: str = "filename") -> str:
    """Allow only plain relative filenames with no path separators, traversal, or control characters."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"invalid {label}: empty")
    if "/" in name or "\\" in name or ":" in name or "\x00" in name or ".." in name:
        raise ValueError(f"unsafe {label}: {name!r}")
    if Path(name).name != name or not _SAFE_FILENAME_RE.match(name):
        raise ValueError(f"unsafe {label}: {name!r}")
    return name


def validate_safe_identifier(name: str, label: str = "identifier") -> str:
    """Allow only plain alphanumeric/dot/dash/underscore identifiers (no traversal or separators)."""
    if not isinstance(name, str) or not name or ".." in name or not _SAFE_IDENT_RE.match(name):
        raise ValueError(f"unsafe {label}: {name!r}")
    return name


def validate_safe_repo(repo: str) -> str:
    """Validate an 'owner/model' repository slug with safe path-free components."""
    if not isinstance(repo, str) or repo.count("/") != 1:
        raise ValueError(f"invalid repo slug: {repo!r}")
    owner, name = repo.split("/")
    validate_safe_identifier(owner, "repo owner")
    validate_safe_identifier(name, "repo name")
    return repo


def safe_join(base: Path, *parts: str) -> Path:
    """Join relative path components under base and verify the resolved path stays inside base."""
    base_res = Path(base).resolve()
    cur = base_res
    for part in parts:
        validate_safe_filename(part, "path component")
        cur = cur / part
    target = cur.resolve()
    if not target.is_relative_to(base_res):
        raise ValueError(f"path escapes base directory: {target}")
    return target


def is_valid_ed25519_pubkey(pubkey_hex: str) -> bool:
    """Verify pubkey_hex is a canonical 64-char lowercase hex Ed25519 public key."""
    if not isinstance(pubkey_hex, str) or not _HEX64_RE.match(pubkey_hex):
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
        return True
    except ValueError:
        return False


def is_hf_hub_url(url: str) -> bool:
    """Return True strictly for https://huggingface.co (standard port 443)."""
    p = urlparse(url)
    return p.scheme == "https" and (p.hostname or "").lower() == "huggingface.co" and p.port in (None, 443)


def _is_non_public_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_http_url(url: str, *, allow_private_http: bool = False) -> str:
    """Validate URL scheme and enforce SSRF guards (always blocking link-local metadata IPs)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError(f"invalid URL: {url!r}")
    host = p.hostname
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified):
        raise ValueError(f"refusing link-local/metadata IP URL: {url!r}")
    if not allow_private_http:
        if p.scheme != "https":
            raise ValueError(f"refusing non-HTTPS URL: {url!r}")
        if ip_obj is not None:
            if _is_non_public_ip(host):
                raise ValueError(f"refusing non-public IP URL: {url!r}")
        else:
            # Hostname: resolve and block any private/loopback/link-local address.
            try:
                infos = socket.getaddrinfo(host, p.port or 443, type=socket.SOCK_STREAM)
            except socket.gaierror as gexc:
                raise ValueError(f"failed to resolve host {host!r}: {gexc}") from gexc
            for info in infos:
                ip = info[4][0]
                if _is_non_public_ip(ip):
                    raise ValueError(f"refusing URL resolving to non-public address {ip}: {url!r}")
    return url


def build_ssl_context(ca_cert: str | bool | None) -> ssl.SSLContext | bool:
    """Build an SSLContext combining system/certifi CAs with an optional custom CA file."""
    if ca_cert is False:
        return False
    if ca_cert is True or ca_cert is None:
        return True
    ca_path = str(ca_cert).strip()
    if not ca_path:
        return True
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    ctx.load_verify_locations(cafile=ca_path)
    return ctx


def get_or_create_host_id(root_dir: Path | None = None) -> str:
    """Return a persistent random host identifier stored 0600 (never leaks OS hostname)."""
    base = Path(root_dir) if root_dir is not None else (Path.home() / ".oblit-swarm")
    base.mkdir(parents=True, exist_ok=True)
    p = base / "host.id"
    if p.is_file():
        val = p.read_text(encoding="utf-8").strip()
        if val and _SAFE_IDENT_RE.match(val):
            return val
    val = "host-" + secrets.token_hex(12)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(p, flags, 0o600)
    try:
        os.write(fd, (val + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return val


def sanitize_csv_cell(val: Any) -> Any:
    """Neutralize spreadsheet formula injection (=, +, -, @, tab, CR) on string CSV cells."""
    if not isinstance(val, str) or not val:
        return val
    stripped = val.lstrip(" ")
    if stripped and stripped[0] in _CSV_DANGEROUS_PREFIXES:
        return "'" + val
    return val


def body_sha256_hex(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def sign_worker_request(
    keypair: KeyPair,
    method: str,
    path: str,
    body: bytes = b"",
    *,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build Ed25519 authentication headers for worker->coordinator HTTP requests."""
    ts = str(int(time.time()))
    nonce = secrets.token_hex(16)
    payload: dict[str, Any] = {
        "method": method.upper(),
        "path": path,
        "body_sha256": body_sha256_hex(body),
        "ts": ts,
        "nonce": nonce,
    }
    if extra:
        payload["extra"] = {k.lower(): str(v) for k, v in sorted(extra.items())}
    sig = keypair.sign_object(REQUEST_SIG_DOMAIN, payload)
    headers = {
        "X-Oblit-Pubkey": keypair.public_hex,
        "X-Oblit-Timestamp": ts,
        "X-Oblit-Nonce": nonce,
        "X-Oblit-Signature": sig,
    }
    if extra:
        headers.update(extra)
    return headers


class RequestReplayGuard:
    """Bounded in-memory replay cache with timestamp skew enforcement for signed worker requests."""

    def __init__(self, *, max_skew_seconds: float = 600.0) -> None:
        self.max_skew_seconds = max_skew_seconds
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def verify(
        self,
        headers: Any,
        method: str,
        path: str,
        body: bytes,
        *,
        signed_extra_headers: tuple[str, ...] = (),
    ) -> str:
        """Verify Ed25519 signed request headers and return the authenticated lowercase pubkey."""
        pubkey = str(headers.get("x-oblit-pubkey") or "").strip().lower()
        ts_raw = str(headers.get("x-oblit-timestamp") or "").strip()
        nonce = str(headers.get("x-oblit-nonce") or "").strip()
        sig = str(headers.get("x-oblit-signature") or "").strip()
        if not (pubkey and ts_raw and nonce and sig):
            raise PermissionError("missing worker authentication headers")
        if not is_valid_ed25519_pubkey(pubkey):
            raise PermissionError("invalid worker Ed25519 public key")
        try:
            ts = int(ts_raw)
        except ValueError as exc:
            raise PermissionError("invalid request timestamp") from exc
        now = time.time()
        if abs(now - ts) > self.max_skew_seconds:
            raise PermissionError("signed request timestamp outside allowed clock skew")

        payload: dict[str, Any] = {
            "method": method.upper(),
            "path": path,
            "body_sha256": body_sha256_hex(body),
            "ts": ts_raw,
            "nonce": nonce,
        }
        if signed_extra_headers:
            extra_map = {}
            for hk in signed_extra_headers:
                hv = headers.get(hk)
                if hv is not None:
                    extra_map[hk.lower()] = str(hv)
            if extra_map:
                payload["extra"] = dict(sorted(extra_map.items()))

        if not verify_object(pubkey, sig, REQUEST_SIG_DOMAIN, payload):
            raise PermissionError("invalid worker request Ed25519 signature")

        replay_key = f"{pubkey}:{nonce}"
        with self._lock:
            if len(self._seen) > 10_000:
                cutoff = now - self.max_skew_seconds
                self._seen = {k: v for k, v in self._seen.items() if v >= cutoff}
            if replay_key in self._seen:
                raise PermissionError("replayed worker request nonce")
            self._seen[replay_key] = now
        return pubkey
