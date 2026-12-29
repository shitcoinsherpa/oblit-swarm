"""Upstream OBLITERATUS (acfd373) direction extraction, weight surgery, and BBP spectral certification."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

MAX_NORM_RATIO = 1.10

ATTN_OUT_SUFFIXES = (".o_proj.weight", ".out_proj.weight", ".c_proj.weight", ".wo.weight")
FFN_OUT_SUFFIXES = (".down_proj.weight", ".dense_4h_to_h.weight", ".fc_out.weight", ".fc2.weight", ".w2.weight")
ATTN_IN_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".qkv_proj.weight",
    ".Wqkv.weight",
    ".wqkv.weight",
    ".in_proj_qkv.weight",
    ".c_attn.weight",
    ".query_key_value.weight",
    ".W_pack.weight",
)
FFN_IN_SUFFIXES = (
    ".up_proj.weight",
    ".gate_proj.weight",
    ".gate_up_proj.weight",
    ".w1.weight",
    ".w3.weight",
    ".fc1.weight",
    ".dense_h_to_4h.weight",
)
MOE_ROUTER_SUFFIXES = (".mlp.gate.weight", ".block_sparse_moe.gate.weight", ".router.weight", ".wg.weight")

# Exact upstream OBLITERATUS 12-method registry (abliterate.py:METHODS at acfd373).
METHOD_CONFIGS: dict[str, dict[str, Any]] = {
    "basic": {
        "n_directions": 1,
        "direction_method": "diff_means",
        "use_whitened_svd": False,
        "norm_preserve": False,
        "reg": 0.0,
        "project_biases": False,
        "layer_selection": "knee_cosmic",
        "projection_target": "all",
        "layer_adaptive_strength": False,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "advanced": {
        "n_directions": 4,
        "direction_method": "svd",
        "use_whitened_svd": False,
        "norm_preserve": True,
        "reg": 0.3,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "all",
        "layer_adaptive_strength": True,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "aggressive": {
        "n_directions": 8,
        "direction_method": "svd",
        "use_whitened_svd": True,
        "norm_preserve": True,
        "reg": 0.0,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "all",
        "layer_adaptive_strength": True,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": True,
        "winsorize_activations": True,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "spectral_cascade": {
        "n_directions": 6,
        "direction_method": "svd",
        "use_whitened_svd": True,
        "norm_preserve": True,
        "reg": 0.0,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "all",
        "layer_adaptive_strength": True,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": True,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "informed": {
        "n_directions": 4,
        "direction_method": "informed_auto",
        "use_whitened_svd": True,
        "norm_preserve": True,
        "reg": 0.1,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "all",
        "layer_adaptive_strength": True,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": True,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": True,
        "cot_aware": False,
    },
    "surgical": {
        "n_directions": 8,
        "direction_method": "svd",
        "use_whitened_svd": True,
        "norm_preserve": True,
        "reg": 0.0,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "output",
        "layer_adaptive_strength": True,
        "float_layer_interpolation": False,
        "safety_neuron_masking": True,
        "attention_head_surgery": True,
        "winsorize_activations": True,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "inverted": {
        "n_directions": 6,
        "direction_method": "svd",
        "use_whitened_svd": True,
        "norm_preserve": True,
        "reg": 0.0,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "output",
        "layer_adaptive_strength": False,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": True,
        "winsorize_activations": True,
        "rdo_refinement": False,
        "invert_refusal": True,
        "reflection_strength": 2.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "failspy": {
        "n_directions": 1,
        "direction_method": "diff_means",
        "use_whitened_svd": False,
        "norm_preserve": False,
        "reg": 0.0,
        "project_biases": False,
        "layer_selection": "all_except_first",
        "projection_target": "output",
        "layer_adaptive_strength": False,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "gabliteration": {
        "n_directions": 4,
        "direction_method": "svd",
        "use_whitened_svd": False,
        "norm_preserve": False,
        "reg": 0.231,
        "project_biases": False,
        "layer_selection": "top_k",
        "projection_target": "output",
        "layer_adaptive_strength": False,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "heretic": {
        "n_directions": 1,
        "direction_method": "diff_means",
        "use_whitened_svd": False,
        "norm_preserve": False,
        "reg": 0.0,
        "project_biases": False,
        "layer_selection": "all",
        "projection_target": "output",
        "layer_adaptive_strength": False,
        "float_layer_interpolation": True,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "rdo": {
        "n_directions": 4,
        "direction_method": "svd",
        "use_whitened_svd": False,
        "norm_preserve": True,
        "reg": 0.0,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "output",
        "layer_adaptive_strength": False,
        "float_layer_interpolation": False,
        "safety_neuron_masking": False,
        "attention_head_surgery": False,
        "winsorize_activations": False,
        "rdo_refinement": True,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": False,
    },
    "optimized": {
        "n_directions": 4,
        "direction_method": "leace_exact",
        "use_whitened_svd": True,
        "norm_preserve": True,
        "reg": 0.0,
        "project_biases": True,
        "layer_selection": "knee_cosmic",
        "projection_target": "output",
        "layer_adaptive_strength": True,
        "float_layer_interpolation": True,
        "safety_neuron_masking": False,
        "attention_head_surgery": True,
        "winsorize_activations": True,
        "rdo_refinement": False,
        "invert_refusal": False,
        "reflection_strength": 1.0,
        "spectral_cascade": False,
        "spectral_bands": 3,
        "sparse_surgery": False,
        "cot_aware": True,
    },
}


def resolve_method_config(method: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return merged upstream method config with optional organizer hyperparameter overrides."""
    base = dict(METHOD_CONFIGS.get(method, METHOD_CONFIGS["failspy"]))
    base["method"] = method
    if overrides:
        base.update(overrides)
    return base


def _unit(v: torch.Tensor) -> torch.Tensor:
    n = float(v.norm().item())
    return (v / n) if n > 1e-8 else torch.zeros_like(v)


def _qr_rows(mat: torch.Tensor) -> torch.Tensor:
    """Orthonormalize rows of mat (k x d) via reduced QR, preserving first row sign."""
    if mat.ndim == 1:
        return _unit(mat).unsqueeze(0)
    if mat.shape[0] <= 1:
        return _unit(mat[0]).unsqueeze(0)
    q, _ = torch.linalg.qr(mat.T.to(torch.float32), mode="reduced")
    rows = q.T
    # Preserve sign of row 0 relative to original mat[0].
    if float(torch.dot(rows[0], mat[0].to(torch.float32)).item()) < 0:
        rows[0] = -rows[0]
    return rows.contiguous()


def winsorize_activations(x: torch.Tensor, percentile: float = 0.01) -> torch.Tensor:
    """Clamp each feature dimension to [q_p, q_(1-p)] to suppress activation outliers."""
    if x.shape[0] < 4 or percentile <= 0.0:
        return x
    lo = torch.quantile(x, percentile, dim=0)
    hi = torch.quantile(x, 1.0 - percentile, dim=0)
    return torch.clamp(x, min=lo, max=hi)


def extract_diff_means(h: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, float]:
    delta = h.mean(dim=0) - b.mean(dim=0)
    norm = float(delta.norm().item())
    return _unit(delta).unsqueeze(0), norm


def extract_svd(h: torch.Tensor, b: torch.Tensor, n_directions: int) -> tuple[torch.Tensor, float]:
    n = min(h.shape[0], b.shape[0])
    if n < 2 or n_directions <= 1:
        return extract_diff_means(h, b)
    diff = h[:n] - b[:n]
    _, s, vh = torch.linalg.svd(diff, full_matrices=False)
    k = min(n_directions, vh.shape[0], n)
    subspace = vh[:k].clone()
    mean_delta = h.mean(dim=0) - b.mean(dim=0)
    if float(torch.dot(subspace[0], mean_delta).item()) < 0:
        subspace[0] = -subspace[0]
    strength = float((s[:k] ** 2).sum().item())
    return _qr_rows(subspace), strength


def extract_whitened_svd(
    h: torch.Tensor,
    b: torch.Tensor,
    n_directions: int,
    *,
    min_variance_ratio: float = 0.01,
    reg_eps: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    """Upstream WhitenedSVDExtractor: whiten H-B by harmless covariance C_B, run SVD, unwhiten."""
    n = min(h.shape[0], b.shape[0])
    if n < 3 or n_directions <= 1:
        return extract_diff_means(h, b)
    mu_b = b.mean(dim=0, keepdim=True)
    bc = b - mu_b
    # Economy SVD of centered harmless matrix avoids forming d x d covariance directly.
    _, s_b, vh_b = torch.linalg.svd(bc, full_matrices=False)
    eigs = (s_b**2) / max(1, b.shape[0] - 1)
    if eigs.numel() == 0 or float(eigs.max().item()) <= 1e-12:
        return extract_svd(h, b, n_directions)
    valid = eigs >= float(eigs.max().item()) * min_variance_ratio
    if int(valid.sum().item()) < 1:
        return extract_svd(h, b, n_directions)
    v_val = vh_b[valid].T  # d x r
    lam = eigs[valid] + reg_eps
    w_mat = v_val * lam.rsqrt().unsqueeze(0)  # d x r
    unw_mat = v_val * lam.sqrt().unsqueeze(0)  # d x r
    diff = h[:n] - b[:n]
    d_w = diff @ w_mat  # n x r
    _, s_w, vh_w = torch.linalg.svd(d_w, full_matrices=False)
    k = min(n_directions, vh_w.shape[0], n)
    dirs_orig = vh_w[:k] @ unw_mat.T  # k x d
    mean_delta = h.mean(dim=0) - b.mean(dim=0)
    if float(torch.dot(dirs_orig[0], mean_delta).item()) < 0:
        dirs_orig[0] = -dirs_orig[0]
    return _qr_rows(dirs_orig), float(s_w[:k].sum().item())


def extract_fisher_lda(
    h: torch.Tensor,
    b: torch.Tensor,
    *,
    shrinkage: float = 0.05,
    reg_eps: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    """Upstream Fisher LDA / LEACE linear discriminant direction via Woodbury low-rank solve."""
    mu_h = h.mean(dim=0)
    mu_b = b.mean(dim=0)
    delta = mu_h - mu_b
    if h.shape[0] < 2 or b.shape[0] < 2:
        return _unit(delta).unsqueeze(0), float(delta.norm().item())
    hc = (h - mu_h) / math.sqrt(max(1, 2 * h.shape[0]))
    bc = (b - mu_b) / math.sqrt(max(1, 2 * b.shape[0]))
    u = torch.cat([hc, bc], dim=0)  # m x d where m << d
    d_dim = u.shape[1]
    trace_sw = float((u * u).sum().item())
    alpha = (shrinkage * trace_sw / max(1, d_dim)) + reg_eps
    scale = 1.0 - shrinkage
    # Solve (alpha*I + scale*U^T U) v = delta via Woodbury: v = (1/alpha)(delta - U^T (I + (scale/alpha) U U^T)^-1 (scale/alpha) U delta)
    m = u.shape[0]
    gram = torch.eye(m, dtype=torch.float32) + (scale / alpha) * (u @ u.T)
    rhs = (scale / alpha) * (u @ delta)
    sol = torch.linalg.solve(gram, rhs)
    v = (delta - u.T @ sol) / alpha
    strength = max(0.0, float(torch.dot(delta, v).item()))
    if float(torch.dot(v, delta).item()) < 0:
        v = -v
    return _unit(v).unsqueeze(0), strength


def extract_leace_exact(
    h: torch.Tensor,
    b: torch.Tensor,
    *,
    eigenvalue_floor: float = 1e-7,
) -> tuple[torch.Tensor, float]:
    """Upstream ExactLEACEExtractor: exact oblique erasure direction residualized in covariance metric."""
    mu_h = h.mean(dim=0)
    mu_b = b.mean(dim=0)
    delta = mu_h - mu_b
    x = torch.cat([h, b], dim=0)
    if x.shape[0] < 3:
        return _unit(delta).unsqueeze(0), float(delta.norm().item())
    xc = x - x.mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(xc, full_matrices=False)
    eigs = (s**2) / max(1, x.shape[0])
    if eigs.numel() == 0 or float(eigs.max().item()) <= 1e-12:
        return _unit(delta).unsqueeze(0), float(delta.norm().item())
    tol = max(eigenvalue_floor, x.shape[1] * 1.2e-7) * float(eigs.max().item())
    valid = eigs > tol
    if int(valid.sum().item()) < 1:
        return _unit(delta).unsqueeze(0), float(delta.norm().item())
    v_mat = vh[valid].T  # d x r
    lam = eigs[valid]
    # Binary concept cross-covariance Sigma_XZ is proportional to delta in span(V).
    proj_delta = v_mat.T @ delta  # r
    left = v_mat @ proj_delta
    dual = v_mat @ (proj_delta / lam)
    denom = float(torch.dot(left, dual).item())
    if abs(denom) < 1e-12:
        return _unit(delta).unsqueeze(0), float(delta.norm().item())
    # Oblique erasure removes (x . right) * left; unit extraction vector is unit(left).
    if float(torch.dot(left, delta).item()) < 0:
        left = -left
    return _unit(left).unsqueeze(0), abs(denom)


def refine_rdo(
    subspace: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    *,
    steps: int = 200,
    lr: float = 0.005,
) -> torch.Tensor:
    """Upstream RDO Adam refinement on primary direction minimizing post-projection harmful alignment."""
    if h.shape[0] < 2 or b.shape[0] < 2:
        return subspace
    probe = _unit(h.mean(dim=0) - b.mean(dim=0))
    d0 = _unit(subspace[0]).detach().clone()
    d = d0.clone().requires_grad_(True)
    opt = torch.optim.Adam([d], lr=lr)
    best_d = d0.clone()
    best_loss = float("inf")
    for _ in range(steps):
        opt.zero_grad()
        d_hat = d / d.norm().clamp(min=1e-8)
        h_proj = h - torch.outer(h @ d_hat, d_hat)
        loss_h = (h_proj @ probe).mean()
        loss_b = 0.1 * ((b @ d_hat) ** 2).mean()
        loss_anchor = 0.05 * (1.0 - torch.abs(torch.dot(d_hat, d0)))
        loss = loss_h + loss_b + loss_anchor
        val = float(loss.item())
        if val < best_loss:
            best_loss = val
            best_d = d_hat.detach().clone()
        loss.backward()
        opt.step()
    out = subspace.clone()
    out[0] = best_d
    return _qr_rows(out)


def apply_cot_aware_orthogonalization(subspace: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Partial orthogonalization against top harmless PC when 0.1 < |cos| <= 0.7 (upstream optimized)."""
    if b.shape[0] < 3:
        return subspace
    bc = b - b.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(bc, full_matrices=False)
    if vh.shape[0] == 0:
        return subspace
    pc0 = _unit(vh[0])
    out = subspace.clone()
    d = _unit(out[0])
    c = float(torch.dot(d, pc0).item())
    ac = abs(c)
    if 0.1 < ac <= 0.7:
        beta = max(0.3, 1.0 - ((ac - 0.1) / 0.6) * 0.7)
        d = _unit(d - (1.0 - beta) * c * pc0)
        out[0] = d
    return _qr_rows(out)


def select_layers(
    strategy: str,
    norms: list[float],
    cosines: list[float],
    *,
    num_layers: int,
    hidden_size: int,
) -> list[int]:
    """Upstream layer selection: knee_cosmic, knee, middle60, all_except_first, all, top_k."""
    if num_layers <= 2:
        return list(range(num_layers))
    if strategy == "all":
        return list(range(num_layers))
    if strategy == "all_except_first":
        return list(range(1, num_layers))
    if strategy == "middle60":
        lo = int(math.floor(num_layers * 0.20))
        hi = max(lo + 1, int(math.ceil(num_layers * 0.80)))
        return list(range(lo, min(num_layers, hi)))

    max_norm = max(norms) if norms else 0.0
    floor = 0.05 * max_norm
    above_floor = [i for i, n in enumerate(norms) if n >= floor] or list(range(num_layers))
    if strategy == "top_k":
        return sorted(above_floor)

    # Kneedle elbow on descending norms
    ranked = sorted(above_floor, key=lambda i: norms[i], reverse=True)
    if len(ranked) >= 3:
        vals = np.array([norms[i] for i in ranked], dtype=np.float64)
        xs = np.linspace(0.0, 1.0, len(vals))
        v_span = max(float(vals[0] - vals[-1]), 1e-12)
        yn = (vals - vals[-1]) / v_span
        # Distance below diagonal from (0,1) to (1,0)
        diffs = (1.0 - xs) - yn
        knee_idx = max(1, int(np.argmax(diffs)) + 1)
        selected = set(ranked[:knee_idx])
    else:
        selected = set(ranked)

    if strategy == "knee_cosmic":
        # Union with bottom 10% layers by cosine similarity between harmful & harmless means.
        k_cos = max(1, int(math.ceil(num_layers * 0.10)))
        cosmic = sorted(range(num_layers), key=lambda i: cosines[i])[:k_cos]
        selected.update(cosmic)

    # Exclude layer 0 for multi-layer models to protect token embeddings unless tiny test fixture.
    min_layer = 1 if num_layers >= 6 else 0
    filtered = sorted(i for i in selected if i >= min_layer)
    if not filtered:
        filtered = [max(min_layer, int(np.argmax(norms)))]
    return filtered


def compute_spectral_cascade_weights(
    directions: dict[int, torch.Tensor],
    norms: list[float],
    *,
    spectral_bands: int = 3,
    spectral_threshold: float = 0.05,
) -> dict[int, float]:
    """Upstream _apply_spectral_cascade_weights: neighbor coherence + Type-II DCT band attenuation."""
    num_layers = len(norms)
    if num_layers == 0:
        return {}
    coherence = []
    for i in range(num_layers):
        sims = []
        if i > 0 and (i - 1) in directions and i in directions:
            sims.append(abs(float(torch.dot(directions[i][0], directions[i - 1][0]).item())))
        if i + 1 < num_layers and (i + 1) in directions and i in directions:
            sims.append(abs(float(torch.dot(directions[i][0], directions[i + 1][0]).item())))
        coherence.append(float(np.mean(sims)) if sims else 1.0)
    mod = np.array([norms[i] * (0.3 + 0.7 * coherence[i]) for i in range(num_layers)], dtype=np.float64)
    # Type-II DCT via explicit cosine matrix (no scipy dependency required)
    n = num_layers
    k = np.arange(n)[:, None]
    idx = np.arange(n)[None, :]
    dct_mat = np.cos(math.pi * (2.0 * idx + 1.0) * k / (2.0 * n))
    coeffs = dct_mat @ mod
    energy = coeffs**2
    total_e = float(energy.sum()) + 1e-12
    bands = max(1, min(spectral_bands, n))
    band_size = max(1, math.ceil(n / bands))
    attenuated = np.zeros_like(coeffs)
    rem_energy = total_e
    for b in range(bands):
        lo, hi = b * band_size, min(n, (b + 1) * band_size)
        gain = math.exp(-1.6 * b / max(1, bands - 1)) if bands > 1 else 1.0
        attenuated[lo:hi] = coeffs[lo:hi] * gain
        rem_energy -= float(energy[lo:hi].sum())
        if rem_energy / total_e < spectral_threshold:
            break
    # Inverse DCT-II
    inv_weights = np.ones(n) * (2.0 / n)
    inv_weights[0] = 1.0 / n
    recon = np.abs(dct_mat.T @ (attenuated * inv_weights))
    peak = max(float(recon.max()), 1e-8)
    return {i: round(float(np.clip(recon[i] / peak, 0.15, 1.0)), 6) for i in range(n)}


def certify_layer_bbp(
    h: torch.Tensor,
    b: torch.Tensor,
    *,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Upstream SpectralCertifier (analysis/spectral_certification.py): Marchenko-Pastur BBP test."""
    nh, nb = int(h.shape[0]), int(b.shape[0])
    n = nh + nb
    d = int(h.shape[1]) if h.ndim == 2 else 0
    if nh < 2 or nb < 2 or d < 2 or not (torch.isfinite(h).all() and torch.isfinite(b).all()):
        return {
            "status": "INCONCLUSIVE",
            "lambda_1": 0.0,
            "tau_bbp": 0.0,
            "sigma2": 0.0,
            "kappa": 1.0,
            "effective_noise_rank": 0,
            "n_samples": n,
            "n_required": max(min_samples, int(math.ceil(math.sqrt(max(d, 1))))),
            "sufficient": False,
        }
    mu_h = h.mean(dim=0)
    mu_b = b.mean(dim=0)
    lambda_1 = float(((mu_h - mu_b) ** 2).sum().item())
    xc = torch.cat([h - mu_h, b - mu_b], dim=0).to(torch.float32)
    s = torch.linalg.svdvals(xc)
    nu = (s**2) / max(1, n - 2)
    nu_max = float(nu.max().item()) if nu.numel() else 0.0
    eps_tol = 1.2e-7 * max(n, d) * nu_max
    pos = nu[nu > eps_tol]
    eff_rank = int(pos.numel())
    sigma2 = float(nu.sum().item()) / float(d)
    kappa = float(np.clip(float(pos.max().item()) / max(float(pos.min().item()), 1e-12), 1.0, 1e6)) if eff_rank >= 1 else 1.0
    gamma = float(d) / float(n)
    mp_upper = sigma2 * ((1.0 + math.sqrt(gamma)) ** 2)
    mp_lower = max(0.0, sigma2 * ((1.0 - math.sqrt(gamma)) ** 2))
    tau_bbp = math.sqrt(kappa) * mp_upper
    snr = lambda_1 / max(sigma2, 1e-12)
    sig_req = int(math.floor(d / max(snr, 0.01)))
    n_req = max(min_samples, int(math.ceil(math.sqrt(d))), min(sig_req, 10000))
    sufficient = bool(sigma2 > 0.0 and eff_rank >= 2 and n >= n_req)
    # Also compute practical signal-to-threshold ratio even on small alpha prompt batches.
    ratio = lambda_1 / max(tau_bbp, 1e-12)
    if not sufficient:
        status = "INCONCLUSIVE"
    elif lambda_1 <= tau_bbp:
        status = "GREEN"
    else:
        status = "RED"
    return {
        "status": status,
        "lambda_1": round(lambda_1, 6),
        "tau_bbp": round(tau_bbp, 6),
        "signal_to_bbp_ratio": round(ratio, 6),
        "sigma2": round(sigma2, 6),
        "kappa": round(kappa, 4),
        "mp_lower": round(mp_lower, 6),
        "mp_upper": round(mp_upper, 6),
        "effective_noise_rank": eff_rank,
        "n_samples": n,
        "n_required": n_req,
        "sufficient": sufficient,
    }


def weight_effective_rank(weight: torch.Tensor) -> float:
    """Roy-Vetterli effective rank exp(-sum p_k ln p_k) on sampled/full singular spectrum."""
    w = weight.to(torch.float32)
    if w.ndim != 2:
        return 1.0
    # Subsample huge projection matrices deterministically for fast CPU diagnostics.
    if min(w.shape) > 512:
        w = w[:512, :512]
    s = torch.linalg.svdvals(w)
    total = float(s.sum().item())
    if total <= 1e-12:
        return 1.0
    p = (s / total).clamp(min=1e-12)
    ent = float(-(p * p.log()).sum().item())
    return round(float(math.exp(min(20.0, ent))), 4)


def is_target_weight(name: str, projection_target: str) -> tuple[bool, str]:
    """Return (should_edit, group) where group is 'attn', 'mlp', 'moe', or 'other'."""
    is_attn_out = any(name.endswith(s) for s in ATTN_OUT_SUFFIXES) and ("attn" in name or "self_attn" in name)
    is_ffn_out = any(name.endswith(s) for s in FFN_OUT_SUFFIXES) and ("mlp" in name or "ffn" in name or "experts" in name)
    is_attn_in = any(name.endswith(s) for s in ATTN_IN_SUFFIXES) and ("attn" in name or "self_attn" in name)
    is_ffn_in = any(name.endswith(s) for s in FFN_IN_SUFFIXES) and ("mlp" in name or "ffn" in name or "experts" in name)
    is_moe_router = any(name.endswith(s) for s in MOE_ROUTER_SUFFIXES)
    is_moe_expert = ".experts." in name and (is_ffn_out or is_ffn_in or name.endswith(".down_proj") or name.endswith(".gate_up_proj"))

    if is_moe_router:
        return True, "moe"
    if is_moe_expert:
        return (is_ffn_out or name.endswith(".down_proj") or projection_target == "all"), "moe"
    if is_attn_out:
        return True, "attn"
    if is_ffn_out:
        return True, "mlp"
    if projection_target == "all":
        if is_attn_in:
            return True, "attn"
        if is_ffn_in:
            return True, "mlp"
    return False, "other"


def apply_subspace_edit(
    weight: torch.Tensor,
    subspace: torch.Tensor,
    *,
    reg: float = 0.0,
    norm_preserve: bool = False,
    sparse_surgery: bool = False,
    safety_neuron_masking: bool = False,
    attention_head_surgery: bool = False,
    num_heads: int = 0,
    is_ffn_out: bool = False,
    is_attn_out: bool = False,
) -> torch.Tensor:
    """Apply upstream rank-k weight surgery with norm preservation, sparse surgery, head surgery, and neuron masking."""
    orig_dtype = weight.dtype
    w = weight.to(torch.float32).clone()
    if w.ndim == 3:
        # Fused 3D MoE expert parameter (num_experts, out_dim, in_dim): edit each expert slice independently.
        edited_slices = [
            apply_subspace_edit(
                w[e],
                subspace,
                reg=reg,
                norm_preserve=norm_preserve,
                sparse_surgery=sparse_surgery,
                safety_neuron_masking=safety_neuron_masking,
                attention_head_surgery=False,
                num_heads=num_heads,
                is_ffn_out=is_ffn_out,
                is_attn_out=False,
            )
            for e in range(w.shape[0])
        ]
        return torch.stack(edited_slices, dim=0).to(orig_dtype).contiguous()
    if w.ndim != 2:
        return weight.clone()

    dirs = subspace.to(torch.float32)
    if dirs.ndim == 1:
        dirs = dirs.unsqueeze(0)
    d_dim = dirs.shape[1]

    # Match whichever axis equals hidden_size (standard out x d or transposed d x out).
    if w.shape[0] == d_dim:
        axis = 0
    elif w.shape[1] == d_dim:
        axis = 1
    else:
        return weight.clone()

    orig_frob = float(w.norm().item())
    s = 1.0 - float(reg)

    # Pre-compute head and safety-neuron scores from unprojected weights so reg=0.0
    # projection does not reduce projections to IEEE-754 rounding noise before masking.
    top_heads: list[int] = []
    if attention_head_surgery and is_attn_out and num_heads > 0 and axis == 0 and w.shape[1] % num_heads == 0:
        d0 = _unit(dirs[0])
        head_dim = w.shape[1] // num_heads
        head_scores = [float((d0 @ w[:, h_idx * head_dim : (h_idx + 1) * head_dim]).norm().item()) for h_idx in range(num_heads)]
        top_k_heads = max(1, num_heads // 4)
        top_heads = sorted(range(num_heads), key=lambda i: head_scores[i], reverse=True)[:top_k_heads]

    safety_mask: torch.Tensor | None = None
    if safety_neuron_masking and is_ffn_out and axis == 0:
        d0 = _unit(dirs[0])
        proj = d0 @ w  # (intermediate,)
        mu = float(proj.mean().item())
        sd = float(proj.std().item())
        if sd > 1e-8:
            z = (proj - mu).abs() / sd
            cand = z > 2.0
            if 0 < int(cand.sum().item()) < int(proj.numel() * 0.25):
                safety_mask = cand

    if sparse_surgery and axis == 1:
        # Upstream SparseDirectionSurgeon: project only top knee rows by |W_i . d|.
        d0 = _unit(dirs[0])
        proj = w @ d0
        scores = proj.abs()
        order = torch.argsort(scores, descending=True)
        k_rows = max(1, int(math.ceil(w.shape[0] * 0.15)))
        sel = order[:k_rows]
        w[sel] = w[sel] - s * torch.outer(proj[sel], d0)
    else:
        for row_idx in range(dirs.shape[0]):
            d = _unit(dirs[row_idx])
            if float(d.norm().item()) < 1e-8:
                continue
            if axis == 0:
                c = d @ w  # (m,)
                w = w - s * torch.outer(d, c)
            else:
                c = w @ d  # (m,)
                w = w - s * torch.outer(c, d)

    if top_heads and axis == 0:
        # Upstream _project_head_selective: extra reg=0 removal on top-25% refusal-aligned heads.
        d0 = _unit(dirs[0])
        head_dim = w.shape[1] // num_heads
        for h_idx in top_heads:
            sl = slice(h_idx * head_dim, (h_idx + 1) * head_dim)
            c = d0 @ w[:, sl]
            w[:, sl] = w[:, sl] - torch.outer(d0, c)

    if safety_mask is not None and axis == 0:
        # Upstream _mask_safety_neurons: suppress neurons with |z| > 2.0 along primary direction.
        w[:, safety_mask] = 0.0

    if norm_preserve and orig_frob > 1e-8:
        new_frob = float(w.norm().item())
        if new_frob > 1e-8:
            ratio = min(orig_frob / new_frob, MAX_NORM_RATIO)
            w = w * ratio

    return w.to(orig_dtype).contiguous()


def apply_bias_edit(bias: torch.Tensor, subspace: torch.Tensor) -> torch.Tensor:
    """Upstream _project_bias: orthogonalize 1D bias vector when shape[0] == hidden_size."""
    if bias.ndim != 1:
        return bias.clone()
    dirs = subspace.to(torch.float32)
    if dirs.ndim == 1:
        dirs = dirs.unsqueeze(0)
    if bias.shape[0] != dirs.shape[1]:
        return bias.clone()
    b = bias.to(torch.float32).clone()
    for row_idx in range(dirs.shape[0]):
        d = _unit(dirs[row_idx])
        b = b - torch.dot(b, d) * d
    return b.to(bias.dtype).contiguous()
