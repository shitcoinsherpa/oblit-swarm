"""Content-addressed immutable blob store, finiteness validation, and tensor agreement checker."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

from oblit_swarm.crypto import sha256_bytes


class BlobStore:
    """Content-addressed immutable blob store for intermediate activations and deltas."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        raw = digest.removeprefix("sha256:")
        if len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw):
            raise ValueError(f"invalid sha256 digest: {digest}")
        return self.root / raw[:2] / raw

    def put(self, data: bytes) -> str:
        digest = sha256_bytes(data)
        target = self._path(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp." + uuid.uuid4().hex[:8])
            tmp.write_bytes(data)
            tmp.replace(target)
        return digest

    def get(self, digest: str) -> bytes:
        p = self._path(digest)
        if not p.exists():
            raise FileNotFoundError(f"blob not found: {digest}")
        data = p.read_bytes()
        if sha256_bytes(data) != digest:
            raise ValueError(f"corrupt blob on disk: {digest}")
        return data

    def path_for(self, digest: str) -> Path:
        p = self._path(digest)
        if not p.exists():
            raise FileNotFoundError(f"blob not found: {digest}")
        return p

    def put_file(self, src_tmp: Path, digest: str) -> str:
        target = self._path(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            src_tmp.replace(target)
        else:
            src_tmp.unlink(missing_ok=True)
        return digest

    def exists(self, digest: str) -> bool:
        return self._path(digest).exists()

    def total_bytes(self) -> int:
        total = 0
        for p in self.root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def delete_unreferenced(self, referenced_digests: set[str], *, min_age_seconds: float = 0.0) -> int:
        """Delete immutable blobs not in referenced_digests (and older than min_age_seconds)."""
        keep = {d.removeprefix("sha256:").lower() for d in referenced_digests if d}
        now = time.time()
        deleted = 0
        for p in list(self.root.rglob("*")):
            if not p.is_file():
                continue
            if p.name.startswith(".upload-") or ".tmp." in p.name:
                continue
            if p.name in keep:
                continue
            try:
                if min_age_seconds > 0 and (now - p.stat().st_mtime) < min_age_seconds:
                    continue
                p.unlink()
                deleted += 1
            except OSError:
                pass
        return deleted


def tensors_agree_stats(
    a_raw: Any,
    b_raw: Any,
    *,
    atol: float,
    rtol: float,
    sign_invariant: bool = False,
) -> tuple[bool, float, float]:
    """Compare two tensors in float64 with strict shape & finiteness checks.

    Returns (agreed, max_abs_diff, cosine_similarity).
    Floating-point tensors agree if either elementwise allclose(rtol, atol) holds or
    vector metrics hold: cosine >= min(0.99, 1 - rtol) and (rel_L2 <= max(rtol * 5, 0.10) or rms_diff <= atol).
    When sign_invariant=True (e.g. SVD directions/subspaces), evaluates unsigned cosine / projector agreement.
    """
    import torch

    if a_raw.shape != b_raw.shape:
        return False, float("inf"), -1.0
    if not a_raw.is_floating_point():
        eq = bool(torch.equal(a_raw, b_raw))
        return eq, 0.0 if eq else 1.0, 1.0 if eq else 0.0

    a = a_raw.to(torch.float64)
    b = b_raw.to(torch.float64)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return False, float("inf"), -1.0

    if a.numel() == 0:
        return True, 0.0, 1.0

    if sign_invariant:
        if a.ndim == 2 and a.shape[0] >= 1:
            # Compare orthonormal row-subspaces via projection matrices P = Q^T Q (invariant to sign and basis rotation).
            pa = a.T @ a
            pb = b.T @ b
            diff_mat = pa - pb
            max_diff = float(diff_mat.abs().max().item())
            na = float(pa.norm().item())
            nb = float(pb.norm().item())
            if na < 1e-12 and nb < 1e-12:
                return True, 0.0, 1.0
            rel_l2 = float(diff_mat.norm().item()) / max(na, nb, 1e-12)
            cos = float((pa * pb).sum().item()) / max(na * nb, 1e-12)
            agreed = rel_l2 <= max(rtol * 5.0, 0.10) and cos >= min(0.99, 1.0 - rtol)
            return agreed, max_diff, cos
        af, bf = a.reshape(-1), b.reshape(-1)
        na = float(af.norm().item())
        nb = float(bf.norm().item())
        if na < 1e-12 and nb < 1e-12:
            return True, 0.0, 1.0
        cos_signed = float(torch.dot(af, bf).item()) / max(na * nb, 1e-12)
        bf_aligned = -bf if cos_signed < 0 else bf
        diff = af - bf_aligned
        max_diff = float(diff.abs().max().item())
        diff_l2 = float(diff.norm().item())
        rms_diff = diff_l2 / max(math.sqrt(af.numel()), 1.0)
        rel_l2 = diff_l2 / max(na, nb, 1e-8)
        cos = abs(cos_signed)
        agreed = (
            bool(torch.allclose(af, bf_aligned, rtol=rtol, atol=atol))
            or (cos >= min(0.99, 1.0 - rtol) and (rel_l2 <= max(rtol * 5.0, 0.10) or rms_diff <= atol))
        )
        return agreed, max_diff, cos

    diff = a - b
    max_diff = float(diff.abs().max().item())
    af, bf = a.reshape(-1), b.reshape(-1)
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    if na < 1e-12 and nb < 1e-12:
        return True, 0.0, 1.0
    diff_l2 = float(diff.norm().item())
    rms_diff = diff_l2 / max(math.sqrt(af.numel()), 1.0)
    rel_l2 = diff_l2 / max(na, nb, 1e-8)
    cos = float(torch.dot(af, bf).item()) / max(na * nb, 1e-12)
    if not (math.isfinite(max_diff) and math.isfinite(rel_l2) and math.isfinite(cos)):
        return False, float("inf"), -1.0
    if bool(torch.allclose(a, b, rtol=rtol, atol=atol)):
        return True, max_diff, cos
    if cos < min(0.99, 1.0 - rtol) or (rel_l2 > max(rtol * 5.0, 0.10) and rms_diff > atol):
        return False, max_diff, cos
    return True, max_diff, cos


def validate_blob_finite(path: Path) -> bool:
    """Verify every floating-point tensor inside a safetensors blob is finite (rejects NaN/Inf)."""
    try:
        import torch
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
                    return False
        return True
    except Exception:
        # Non-safetensors blob (JSON); validate strict finite JSON.
        try:
            data = json.loads(path.read_bytes().decode("utf-8"))
            json.dumps(data, allow_nan=False)
            return True
        except Exception:
            return False


def _meta_json_agree(ja: Any, jb: Any, *, atol: float, rtol: float) -> bool:
    if type(ja) is not type(jb):
        if isinstance(ja, (int, float)) and isinstance(jb, (int, float)) and not isinstance(ja, bool) and not isinstance(jb, bool):
            fa, fb = float(ja), float(jb)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                return False
            return abs(fa - fb) <= max(atol, rtol * max(abs(fa), abs(fb), 1.0))
        return False
    if isinstance(ja, dict):
        if set(ja.keys()) != set(jb.keys()):
            return False
        for k in ja:
            # Skip non-semantic local paths if present in older manifests.
            if k == "export_dir":
                continue
            if not _meta_json_agree(ja[k], jb[k], atol=atol, rtol=rtol):
                return False
        return True
    if isinstance(ja, list):
        if len(ja) != len(jb):
            return False
        return all(_meta_json_agree(x, y, atol=atol, rtol=rtol) for x, y in zip(ja, jb))
    if isinstance(ja, float):
        if not (math.isfinite(ja) and math.isfinite(jb)):
            return False
        return abs(ja - jb) <= max(atol, rtol * max(abs(ja), abs(jb), 1.0))
    return ja == jb


def outputs_agree(
    digest_a: str,
    digest_b: str,
    blobs: BlobStore,
    atol: float,
    rtol: float,
) -> bool:
    """Compare two task output blobs: safetensors tensor agreement (with finiteness) or JSON equality.

    Floating-point tensors agree if elementwise allclose(rtol, atol) holds or vector metrics hold
    (cosine >= min(0.99, 1 - rtol) and either rel_L2 <= max(rtol * 5, 0.10) or rms_diff <= atol).
    Direction/subspace tensors from SVD distillation use sign-invariant subspace comparison.
    """
    try:
        path_a = blobs.path_for(digest_a)
        path_b = blobs.path_for(digest_b)
    except (FileNotFoundError, ValueError):
        return False

    if digest_a == digest_b:
        return validate_blob_finite(path_a)

    try:
        import torch
        from safetensors import safe_open

        with safe_open(str(path_a), framework="pt", device="cpu") as fa, safe_open(
            str(path_b), framework="pt", device="cpu"
        ) as fb:
            keys_a = set(fa.keys())
            if keys_a != set(fb.keys()):
                return False
            for k in sorted(keys_a):
                a_raw = fa.get_tensor(k)
                b_raw = fb.get_tensor(k)
                if k.endswith("_json") and a_raw.dtype == torch.uint8 and b_raw.dtype == torch.uint8:
                    ja = json.loads(bytes(a_raw.tolist()).decode("utf-8"))
                    jb = json.loads(bytes(b_raw.tolist()).decode("utf-8"))
                    if not _meta_json_agree(ja, jb, atol=atol, rtol=rtol):
                        return False
                    continue
                sign_inv = k.startswith("direction.l") or k.startswith("subspace.l")
                ok, _, _ = tensors_agree_stats(a_raw, b_raw, atol=atol, rtol=rtol, sign_invariant=sign_inv)
                if not ok:
                    return False
        return True
    except Exception:
        pass

    try:
        ja = json.loads(blobs.get(digest_a))
        jb = json.loads(blobs.get(digest_b))
        return _meta_json_agree(ja, jb, atol=atol, rtol=rtol)
    except Exception:
        return False
