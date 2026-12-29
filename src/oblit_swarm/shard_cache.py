"""SHA-256 verified, disk-capped, SSRF-safe shard and tokenizer cache."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from oblit_swarm.security import (
    build_ssl_context,
    is_hf_hub_url,
    safe_join,
    validate_http_url,
    validate_safe_filename,
)
from oblit_swarm.spec import OblitStudy, ShardSpec

HF_RESOLVE_BASE = "https://huggingface.co"
MAX_TOKENIZER_FILE_BYTES = 64 * 1024 * 1024
MAX_REDIRECTS = 5

TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "added_tokens.json",
    "tekken.json",
)


def _allow_private_url(url: str) -> bool:
    """Allow explicit localhost/LAN http(s) mirrors configured directly in routing, never arbitrary external redirects."""
    p = urlparse(url)
    return p.hostname in ("127.0.0.1", "localhost", "::1")


def _headers_for_url(url: str, hf_token: str | None) -> dict[str, str]:
    """Send Authorization header strictly to https://huggingface.co."""
    if hf_token and is_hf_hub_url(url):
        return {"Authorization": f"Bearer {hf_token}"}
    return {}


def _verify_for_url(url: str, ca_cert: str | bool) -> object:
    """Never replace system CAs for Hugging Face Hub when using a private tracker CA."""
    if is_hf_hub_url(url):
        return True
    return build_ssl_context(ca_cert)


def _open_checked_stream(
    url: str,
    *,
    headers: dict[str, str],
    ca_cert: str | bool,
    timeout: httpx.Timeout,
    allow_initial_private: bool = False,
) -> tuple[httpx.Client, httpx.Response, str]:
    """Follow up to MAX_REDIRECTS manually, validating each hop against SSRF and stripping cross-origin auth."""
    current = url
    cur_headers = dict(headers)
    for hop in range(MAX_REDIRECTS + 1):
        # Allow explicit LAN/loopback mirrors on initial signed URL; every redirect hop must resolve to a public IP.
        validate_http_url(current, allow_private_http=(allow_initial_private and hop == 0))
        client = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            verify=_verify_for_url(current, ca_cert),
        )
        stream_cm = client.stream("GET", current, headers=cur_headers)
        try:
            resp = stream_cm.__enter__()
        except Exception:
            client.close()
            raise
        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("location")
            stream_cm.__exit__(None, None, None)
            client.close()
            if not loc:
                raise ValueError(f"redirect without Location header from {current}")
            nxt = urljoin(current, loc)
            if urlparse(nxt).netloc.lower() != urlparse(current).netloc.lower():
                cur_headers.pop("Authorization", None)
            current = nxt
            continue
        # Attach context manager so caller closes both stream and client cleanly.
        resp._oblit_stream_cm = stream_cm  # type: ignore[attr-defined]
        return client, resp, current
    raise ValueError(f"too many redirects fetching {url}")


class ShardCache:
    """Disk-bounded shard and tokenizer cache with hard cap enforcement and path safety."""

    def __init__(self, root: Path, max_bytes: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(64 * 1024 * 1024, int(max_bytes))

    def set_max_bytes(self, max_bytes: int) -> None:
        self.max_bytes = max(64 * 1024 * 1024, int(max_bytes))
        self.enforce_budget(0)

    def _model_dir(self, study: OblitStudy) -> Path:
        safe_repo = study.spec.model.repo.replace("/", "__")
        dir_name = f"{safe_repo}__{study.spec.model.revision[:12]}"
        return safe_join(self.root, dir_name)

    def _shard_path(self, study: OblitStudy, filename: str) -> Path:
        validate_safe_filename(filename, "shard filename")
        return safe_join(self._model_dir(study), filename)

    def total_bytes(self) -> int:
        """Count all files inside the shard cache (shards, .gguf, .part, tokenizers)."""
        total = 0
        for p in self.root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def _gc_orphan_parts(self, protected: set[Path]) -> None:
        for p in self.root.rglob("*.part"):
            if p.is_file() and p not in protected:
                try:
                    p.unlink()
                except OSError:
                    pass

    def enforce_budget(self, incoming_bytes: int, *, protected: set[Path] | None = None) -> None:
        """Evict LRU unprotected files until total_bytes + incoming_bytes <= max_bytes; raise if impossible."""
        protected_res = {p.resolve() for p in (protected or set())}
        self._gc_orphan_parts(protected_res)
        files = [p for p in self.root.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        if total + incoming_bytes <= self.max_bytes:
            return
        files.sort(key=lambda p: p.stat().st_atime)
        for p in files:
            if total + incoming_bytes <= self.max_bytes:
                break
            if p.resolve() in protected_res:
                continue
            sz = p.stat().st_size
            try:
                p.unlink()
                total -= sz
            except OSError:
                pass
        if total + incoming_bytes > self.max_bytes:
            need_mb = round((total + incoming_bytes) / (1024 * 1024), 1)
            cap_mb = round(self.max_bytes / (1024 * 1024), 1)
            raise OSError(f"disk_gb limit exceeded: need {need_mb} MB, cap is {cap_mb} MB")

    def check_task_disk_fit(self, study: OblitStudy, filenames: list[str]) -> None:
        """Fail fast before downloading shard 1 if the aggregate task shard set cannot fit in max_bytes."""
        missing_bytes = 0
        protected: set[Path] = set()
        for fn in filenames:
            shard = study.shard_by_name(fn)
            p = self._shard_path(study, fn)
            if p.is_file() and p.stat().st_size == shard.size_bytes:
                protected.add(p)
            else:
                missing_bytes += shard.size_bytes
        self.enforce_budget(missing_bytes, protected=protected)

    def ensure_tokenizer_dir(
        self,
        study: OblitStudy,
        *,
        local_source_dir: Path | None = None,
        hf_token: str | None = None,
        ca_cert: str | bool = True,
    ) -> Path | None:
        """Fetch and verify pinned tokenizer files (or optional files for synthetic models)."""
        tok_dir = safe_join(self._model_dir(study), "tokenizer")
        tok_dir.mkdir(parents=True, exist_ok=True)
        pinned = study.spec.model.tokenizer_files

        if pinned:
            for spec in pinned:
                dst = safe_join(tok_dir, spec.filename)
                if dst.is_file() and dst.stat().st_size == spec.size_bytes and _verify_sha256(dst, spec.sha256):
                    os.utime(dst, None)
                    continue
                self.enforce_budget(spec.size_bytes, protected={tok_dir / s.filename for s in pinned})
                if local_source_dir is not None:
                    src = safe_join(Path(local_source_dir), spec.filename)
                    if src.is_file() and src.stat().st_size == spec.size_bytes and _verify_sha256(src, spec.sha256):
                        dst.write_bytes(src.read_bytes())
                        continue
                urls = [f"{m.rstrip('/')}/{spec.filename}" for m in study.routing.mirrors]
                if study.spec.model.revision != "local":
                    urls.append(f"{HF_RESOLVE_BASE}/{study.spec.model.repo}/resolve/{study.spec.model.revision}/{spec.filename}")
                fetched = False
                last_err: Exception | None = None
                for url in urls:
                    part = dst.with_suffix(dst.suffix + ".part")
                    try:
                        _download_bounded(
                            url,
                            part,
                            max_bytes=spec.size_bytes,
                            exact_size=spec.size_bytes,
                            hf_token=hf_token,
                            ca_cert=ca_cert,
                        )
                        if not _verify_sha256(part, spec.sha256):
                            part.unlink(missing_ok=True)
                            raise ValueError(f"SHA-256 mismatch for tokenizer file {spec.filename}")
                        part.replace(dst)
                        fetched = True
                        break
                    except Exception as exc:
                        part.unlink(missing_ok=True)
                        last_err = exc
                        continue
                if not fetched:
                    raise RuntimeError(f"failed to fetch verified tokenizer file {spec.filename}: {last_err}") from last_err
            return tok_dir

        # Legacy or synthetic studies without pinned tokenizer_files.
        has_core = any((tok_dir / fn).is_file() for fn in ("tokenizer.json", "tokenizer.model", "vocab.json"))
        has_cfg = (tok_dir / "tokenizer_config.json").is_file()
        if has_core and has_cfg:
            return tok_dir

        fetched_any = False
        for fn in TOKENIZER_FILENAMES:
            dst = safe_join(tok_dir, fn)
            if dst.is_file():
                fetched_any = True
                continue
            if local_source_dir is not None:
                src = safe_join(Path(local_source_dir), fn)
                if src.is_file() and src.stat().st_size <= MAX_TOKENIZER_FILE_BYTES:
                    dst.write_bytes(src.read_bytes())
                    fetched_any = True
                    continue
            urls = [f"{m.rstrip('/')}/{fn}" for m in study.routing.mirrors]
            if study.spec.model.revision != "local":
                urls.append(f"{HF_RESOLVE_BASE}/{study.spec.model.repo}/resolve/{study.spec.model.revision}/{fn}")
            for url in urls:
                part = dst.with_suffix(dst.suffix + ".part")
                try:
                    _download_bounded(
                        url,
                        part,
                        max_bytes=MAX_TOKENIZER_FILE_BYTES,
                        exact_size=None,
                        hf_token=hf_token,
                        ca_cert=ca_cert,
                    )
                    if part.stat().st_size > 0:
                        part.replace(dst)
                        fetched_any = True
                        break
                    part.unlink(missing_ok=True)
                except Exception:
                    part.unlink(missing_ok=True)
                    continue

        if fetched_any and any((tok_dir / fn).is_file() for fn in ("tokenizer.json", "tokenizer.model", "vocab.json")):
            return tok_dir
        if study.spec.model.allow_synthetic_tokenizer or study.spec.model.revision in ("local", "local-gguf"):
            return None
        raise RuntimeError(f"failed to fetch required tokenizer files for {study.spec.model.repo}")

    def list_cached_filenames(self, study: OblitStudy) -> list[str]:
        """Return filenames of verified shards currently on disk for locality-aware polling."""
        hits: list[str] = []
        for shard in study.spec.model.shards:
            p = self._shard_path(study, shard.filename)
            if p.is_file() and p.stat().st_size == shard.size_bytes:
                hits.append(shard.filename)
        return hits

    def _candidate_urls(self, study: OblitStudy, shard: ShardSpec) -> list[str]:
        urls: list[str] = []
        for mirror in study.routing.mirrors:
            urls.append(f"{mirror.rstrip('/')}/{shard.filename}")
        if shard.url:
            urls.append(shard.url)
        else:
            urls.append(
                f"{HF_RESOLVE_BASE}/{study.spec.model.repo}/resolve/{study.spec.model.revision}/{shard.filename}"
            )
        return urls

    def ensure_shard(
        self,
        study: OblitStudy,
        filename: str,
        *,
        local_source_dir: Path | None = None,
        hf_token: str | None = None,
        protected: set[Path] | None = None,
        ca_cert: str | bool = True,
    ) -> Path:
        """Return local path to a SHA-256 verified shard, enforcing hard disk and byte caps."""
        shard = study.shard_by_name(filename)
        target = self._shard_path(study, filename)
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.is_file() and target.stat().st_size == shard.size_bytes:
            if _verify_sha256(target, shard.sha256):
                os.utime(target, None)
                return target
            target.unlink(missing_ok=True)

        self.enforce_budget(shard.size_bytes, protected=protected)

        if local_source_dir is not None:
            src = safe_join(Path(local_source_dir), filename)
            if src.is_file() and src.stat().st_size == shard.size_bytes and _verify_sha256(src, shard.sha256):
                target.write_bytes(src.read_bytes())
                return target

        part = target.with_suffix(target.suffix + ".part")
        last_err: Exception | None = None
        for url in self._candidate_urls(study, shard):
            try:
                _download_with_resume(
                    url,
                    part,
                    shard.size_bytes,
                    hf_token=hf_token,
                    ca_cert=ca_cert,
                )
                if not _verify_sha256(part, shard.sha256):
                    part.unlink(missing_ok=True)
                    raise ValueError(f"SHA-256 mismatch for {filename} from {url}")
                part.replace(target)
                os.utime(target, None)
                return target
            except Exception as exc:
                if part.exists() and part.stat().st_size > shard.size_bytes:
                    part.unlink(missing_ok=True)
                last_err = exc
                continue
        raise RuntimeError(f"failed to fetch verified shard {filename}: {last_err}") from last_err


def _verify_sha256(path: Path, expected_hex: str) -> bool:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower() == expected_hex.lower()


def _download_bounded(
    url: str,
    dest: Path,
    *,
    max_bytes: int,
    exact_size: int | None,
    hf_token: str | None,
    ca_cert: str | bool = True,
) -> None:
    headers = _headers_for_url(url, hf_token)
    client, resp, _ = _open_checked_stream(
        url,
        headers=headers,
        ca_cert=ca_cert,
        timeout=httpx.Timeout(10.0, read=30.0),
        allow_initial_private=True,
    )
    try:
        if resp.status_code != 200:
            resp.raise_for_status()
        cl = resp.headers.get("content-length")
        if cl and int(cl) > max_bytes:
            raise ValueError(f"response Content-Length {cl} exceeds limit {max_bytes}")
        written = 0
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1 << 16):
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"download exceeded byte cap {max_bytes}")
                f.write(chunk)
        if exact_size is not None and written != exact_size:
            raise ValueError(f"download size {written} != expected {exact_size}")
    finally:
        resp._oblit_stream_cm.__exit__(None, None, None)  # type: ignore[attr-defined]
        client.close()


def _download_with_resume(
    url: str,
    dest: Path,
    expected_size: int,
    *,
    hf_token: str | None,
    ca_cert: str | bool = True,
) -> None:
    existing = dest.stat().st_size if dest.exists() else 0
    if existing > expected_size:
        dest.unlink(missing_ok=True)
        existing = 0
    if existing == expected_size:
        return

    req_headers = _headers_for_url(url, hf_token)
    mode = "wb"
    if existing > 0:
        req_headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    client, resp, _ = _open_checked_stream(
        url,
        headers=req_headers,
        ca_cert=ca_cert,
        timeout=httpx.Timeout(30.0, read=120.0),
        allow_initial_private=True,
    )
    try:
        if resp.status_code == 200 and existing > 0:
            mode = "wb"
            existing = 0
        elif resp.status_code not in (200, 206):
            resp.raise_for_status()
        cl = resp.headers.get("content-length")
        if cl and existing + int(cl) > expected_size:
            raise ValueError(f"shard Content-Length {existing + int(cl)} exceeds expected {expected_size}")
        written = existing
        with dest.open(mode) as f:
            for chunk in resp.iter_bytes(chunk_size=1 << 20):
                written += len(chunk)
                if written > expected_size:
                    f.close()
                    dest.unlink(missing_ok=True)
                    raise ValueError(f"shard download exceeded pinned size {expected_size} bytes")
                f.write(chunk)
        if written != expected_size:
            raise ValueError(f"incomplete shard download: got {written} of {expected_size} bytes")
    finally:
        resp._oblit_stream_cm.__exit__(None, None, None)  # type: ignore[attr-defined]
        client.close()
