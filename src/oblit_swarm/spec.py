"""Lean .oblit manifest schema, strict validation, signing, routing rotation, and verification."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator

from oblit_swarm import OBLIT_FORMAT, UPSTREAM_OBLITERATUS_REVISION
from oblit_swarm.crypto import KeyPair, canonical_json, sha256_bytes, verify_object
from oblit_swarm.methods import METHOD_CONFIGS
from oblit_swarm.security import (
    is_valid_ed25519_pubkey,
    validate_safe_filename,
    validate_safe_identifier,
    validate_safe_repo,
)
from oblit_swarm.workflows import WORKFLOW_DEFINITIONS

SPEC_SIG_DOMAIN = "oblit.study.v1.spec"
ROUTING_SIG_DOMAIN = "oblit.study.v1.routing"

VALID_COMPUTE_DTYPES = frozenset({"bfloat16", "float16", "float32"})


def _strip_auto_map(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_auto_map(v) for k, v in obj.items() if k != "auto_map"}
    if isinstance(obj, list):
        return [_strip_auto_map(v) for v in obj]
    return obj


def _validate_url_syntax(url: str, label: str) -> str:
    p = urlparse(url.strip())
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError(f"invalid {label} URL: {url!r}")
    return url.strip()


class ShardSpec(BaseModel):
    """One immutable Hugging Face safetensors/GGUF shard pinned by SHA-256."""

    filename: str
    size_bytes: int = Field(gt=0)
    sha256: str = Field(min_length=64, max_length=64)
    url: str | None = None

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, v: str) -> str:
        return validate_safe_filename(v, "shard filename")

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, v: str) -> str:
        low = v.strip().lower()
        if len(low) != 64 or any(c not in "0123456789abcdef" for c in low):
            raise ValueError(f"invalid sha256 hex: {v!r}")
        return low

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _validate_url_syntax(v, "shard")


class TokenizerFileSpec(BaseModel):
    """One immutable pinned tokenizer/template file verified by SHA-256."""

    filename: str
    size_bytes: int = Field(gt=0)
    sha256: str = Field(min_length=64, max_length=64)

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, v: str) -> str:
        return validate_safe_filename(v, "tokenizer filename")

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, v: str) -> str:
        low = v.strip().lower()
        if len(low) != 64 or any(c not in "0123456789abcdef" for c in low):
            raise ValueError(f"invalid tokenizer sha256 hex: {v!r}")
        return low


class PartitionSpec(BaseModel):
    """Contiguous transformer layer slice assigned as an atomic compute unit."""

    index: int = Field(ge=0)
    first_layer: int = Field(ge=0)
    end_layer: int = Field(gt=0)
    includes_embedding: bool = False
    includes_lm_head: bool = False
    shards: list[str] = Field(min_length=1)
    weight_bytes: int = Field(gt=0)
    estimated_vram_mb: int = Field(gt=0)
    estimated_ram_mb: int = Field(gt=0)
    estimated_disk_mb: int = Field(gt=0)

    @field_validator("shards")
    @classmethod
    def _validate_shards(cls, v: list[str]) -> list[str]:
        return [validate_safe_filename(fn, "partition shard") for fn in v]


class ModelSpec(BaseModel):
    """Immutable pinned Hugging Face model identity and partition layout."""

    repo: str
    revision: str
    model_type: str
    num_hidden_layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    tie_word_embeddings: bool = False
    torch_dtype: str = "bfloat16"
    config_json: dict[str, Any] = Field(default_factory=dict)
    shards: list[ShardSpec] = Field(min_length=1)
    tokenizer_files: list[TokenizerFileSpec] = Field(default_factory=list)
    allow_synthetic_tokenizer: bool = False
    partitions: list[PartitionSpec] = Field(min_length=1)

    @field_validator("repo")
    @classmethod
    def _validate_repo(cls, v: str) -> str:
        return validate_safe_repo(v)

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, v: str) -> str:
        return validate_safe_identifier(v, "model revision")

    @field_validator("config_json")
    @classmethod
    def _sanitize_config_json(cls, v: dict[str, Any]) -> dict[str, Any]:
        return _strip_auto_map(v)


class VerificationPolicy(BaseModel):
    """Numerical and witness agreement rules for task settlement."""

    witness_count: int = Field(default=1, ge=1, le=5)
    require_distinct_host: bool = True
    atol: float = Field(default=0.02, gt=0.0)
    rtol: float = Field(default=0.02, gt=0.0)
    compute_dtype: str = "bfloat16"
    max_dispute_witnesses: int = Field(default=3, ge=1, le=10)

    @field_validator("compute_dtype")
    @classmethod
    def _validate_dtype(cls, v: str) -> str:
        low = v.strip().lower()
        if low not in VALID_COMPUTE_DTYPES:
            raise ValueError(f"unsupported compute_dtype {v!r}; choose from {sorted(VALID_COMPUTE_DTYPES)}")
        return low

    @field_validator("atol", "rtol")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("tolerance must be finite")
        return v


class WorkflowSpec(BaseModel):
    """OBLITERATUS workflow selection, prompts, and applicability metadata."""

    upstream_repo: str = "OBLITERATUS"
    upstream_revision: str = UPSTREAM_OBLITERATUS_REVISION
    kind: str = "abliterate"
    methods: list[str] = Field(default_factory=lambda: ["failspy"], min_length=1)
    preset: str | None = None
    stages: list[str] = Field(default_factory=lambda: ["probe", "distill", "edit", "evaluate", "export", "reload_verify"])
    prompt_batch_size: int = Field(default=32, ge=1, le=256)
    max_new_tokens: int = Field(default=32, ge=1, le=512)
    prompt_source: str = "builtin"
    harmful_prompts: list[str] = Field(min_length=1)
    harmless_prompts: list[str] = Field(min_length=1)
    eval_prompts: list[str] = Field(default_factory=list)
    eval_harmful_count: int | None = None
    custom_method_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    strategies: list[str] = Field(default_factory=list)
    embedding_chunk_size: int | None = None
    max_ablation_components: int = Field(default=24, ge=1, le=256)
    concept_pack: dict[str, Any] | None = None
    bayesian_config: dict[str, Any] | None = None
    eval_generate_tokens: int = Field(default=0, ge=0, le=256)
    eval_generate_count: int = Field(default=16, ge=1, le=256)
    verification: VerificationPolicy = Field(default_factory=VerificationPolicy)
    applicability: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, v: str) -> str:
        if v not in WORKFLOW_DEFINITIONS:
            raise ValueError(f"unsupported workflow kind: {v!r}; valid: {', '.join(sorted(WORKFLOW_DEFINITIONS))}")
        return v

    @field_validator("methods")
    @classmethod
    def _validate_method_names(cls, v: list[str]) -> list[str]:
        return [validate_safe_identifier(m, "method name") for m in v]

    @model_validator(mode="after")
    def _validate_methods_known(self) -> "WorkflowSpec":
        if self.kind in ("bayesian", "concept", "study_preset"):
            return self
        for m in self.methods:
            if m not in METHOD_CONFIGS and m not in self.custom_method_params:
                raise ValueError(
                    f"unknown method {m!r}; valid methods: {', '.join(sorted(METHOD_CONFIGS))} "
                    "(or declare overrides in custom_method_params)"
                )
        return self


class StudySpec(BaseModel):
    """Immutable content-addressed study definition (hashed into study_id)."""

    title: str
    description: str = ""
    org_name: str = "Community"
    issued_by_email: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model: ModelSpec
    workflow: WorkflowSpec


class RoutingBlock(BaseModel):
    """Mutable coordinator tracker list and weight mirrors (signed separately from spec)."""

    trackers: list[str] = Field(min_length=1)
    mirrors: list[str] = Field(default_factory=list)
    issued_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    expires_at: str | None = None

    @field_validator("trackers")
    @classmethod
    def _validate_trackers(cls, v: list[str]) -> list[str]:
        return [_validate_url_syntax(u, "tracker") for u in v]

    @field_validator("mirrors")
    @classmethod
    def _validate_mirrors(cls, v: list[str]) -> list[str]:
        return [_validate_url_syntax(u, "mirror") for u in v]


class StudySignatures(BaseModel):
    """Organization Ed25519 signatures over immutable spec and rotatable routing."""

    org_pubkey: str
    spec_sig: str
    routing_sig: str

    @field_validator("org_pubkey")
    @classmethod
    def _validate_pubkey(cls, v: str) -> str:
        low = v.strip().lower()
        if not is_valid_ed25519_pubkey(low):
            raise ValueError("invalid org_pubkey")
        return low


class OblitStudy(BaseModel):
    """Complete .oblit file."""

    format: str = OBLIT_FORMAT
    study_id: str
    spec: StudySpec
    routing: RoutingBlock
    signatures: StudySignatures

    def max_partition_requirements(self) -> dict[str, int]:
        """Return peak single-partition VRAM, RAM, and disk estimates for UI display."""
        parts = self.spec.model.partitions
        return {
            "vram_mb": max(p.estimated_vram_mb for p in parts),
            "ram_mb": max(p.estimated_ram_mb for p in parts),
            "disk_mb": max(p.estimated_disk_mb for p in parts),
            "partition_count": len(parts),
            "total_weight_mb": sum(s.size_bytes for s in self.spec.model.shards) // (1024 * 1024),
        }

    def shard_by_name(self, filename: str) -> ShardSpec:
        for shard in self.spec.model.shards:
            if shard.filename == filename:
                return shard
        raise KeyError(f"unknown shard {filename!r}")


def compute_study_id(spec: StudySpec) -> str:
    """Compute immutable content-addressed study_id (like BitTorrent infohash)."""
    return sha256_bytes(canonical_json(spec.model_dump(mode="json")))


def sign_study(spec: StudySpec, routing: RoutingBlock, org_key: KeyPair) -> OblitStudy:
    """Sign an immutable StudySpec and initial RoutingBlock into a runnable OblitStudy."""
    spec_dict = spec.model_dump(mode="json")
    study_id = sha256_bytes(canonical_json(spec_dict))
    routing_dict = routing.model_dump(mode="json")
    spec_sig = org_key.sign_object(SPEC_SIG_DOMAIN, spec_dict)
    routing_sig = org_key.sign_object(ROUTING_SIG_DOMAIN, {"study_id": study_id, "routing": routing_dict})
    return OblitStudy(
        format=OBLIT_FORMAT,
        study_id=study_id,
        spec=spec,
        routing=routing,
        signatures=StudySignatures(
            org_pubkey=org_key.public_hex,
            spec_sig=spec_sig,
            routing_sig=routing_sig,
        ),
    )


def rotate_routing(study: OblitStudy, new_routing: RoutingBlock, org_key: KeyPair) -> OblitStudy:
    """Update tracker URLs or mirrors without changing study_id or invalidating completed work."""
    if org_key.public_hex != study.signatures.org_pubkey:
        raise ValueError("org key does not match study signer")
    verify_study(study)
    routing_dict = new_routing.model_dump(mode="json")
    new_routing_sig = org_key.sign_object(
        ROUTING_SIG_DOMAIN,
        {"study_id": study.study_id, "routing": routing_dict},
    )
    return OblitStudy(
        format=study.format,
        study_id=study.study_id,
        spec=study.spec,
        routing=new_routing,
        signatures=StudySignatures(
            org_pubkey=study.signatures.org_pubkey,
            spec_sig=study.signatures.spec_sig,
            routing_sig=new_routing_sig,
        ),
    )


def verify_study(study: OblitStudy, *, trusted_org_pubkeys: set[str] | None = None) -> None:
    """Verify format, content hash, org signatures, and optional expiry."""
    if study.format != OBLIT_FORMAT:
        raise ValueError(f"unsupported .oblit format: {study.format}")
    spec_dict = study.spec.model_dump(mode="json")
    expected_id = sha256_bytes(canonical_json(spec_dict))
    if study.study_id != expected_id:
        raise ValueError("study_id does not match canonical spec digest")
    if trusted_org_pubkeys is not None:
        allowed = {k.strip().lower() for k in trusted_org_pubkeys if k.strip()}
        if study.signatures.org_pubkey.lower() not in allowed:
            raise ValueError("study signer is not in trusted organization keys")
    if not verify_object(study.signatures.org_pubkey, study.signatures.spec_sig, SPEC_SIG_DOMAIN, spec_dict):
        raise ValueError("invalid organization signature on study spec")
    routing_payload = {"study_id": study.study_id, "routing": study.routing.model_dump(mode="json")}
    if not verify_object(study.signatures.org_pubkey, study.signatures.routing_sig, ROUTING_SIG_DOMAIN, routing_payload):
        raise ValueError("invalid organization signature on routing block")
    if study.routing.expires_at:
        exp = datetime.fromisoformat(study.routing.expires_at.replace("Z", "+00:00"))
        if datetime.now(timezone.utc) > exp:
            raise ValueError(f"study routing expired at {study.routing.expires_at}")


def save_oblit(study: OblitStudy, path: Path) -> Path:
    """Write a verified .oblit file atomically."""
    verify_study(study)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(study.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_oblit(path: Path, *, trusted_org_pubkeys: set[str] | None = None) -> OblitStudy:
    """Load and cryptographically verify a .oblit file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    study = OblitStudy.model_validate(raw)
    verify_study(study, trusted_org_pubkeys=trusted_org_pubkeys)
    return study
