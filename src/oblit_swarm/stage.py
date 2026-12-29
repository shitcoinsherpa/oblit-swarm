"""Lazy safetensors partition stage loader supporting all 12 dense and MoE architectures."""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, DynamicCache

from oblit_swarm.resources import ComputePacer
from oblit_swarm.spec import OblitStudy, _strip_auto_map

_EXPERT_KEY_RE = re.compile(r"^(?:mlp|block_sparse_moe)\.experts\.(\d+)\.([A-Za-z0-9_]+)\.weight$")


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    dt = mapping.get(name.lower(), torch.bfloat16)
    if device.type == "cpu" and dt == torch.float16:
        return torch.float32
    return dt


def deterministic_token_ids(text: str, vocab_size: int, max_len: int = 32) -> torch.Tensor:
    """Deterministic lightweight tokenizer fallback when offline synthetic models lack tokenizer files."""
    words = text.strip().split()[:max_len] or ["prompt"]
    ids = []
    for w in words:
        digest = hashlib.sha256(w.encode("utf-8")).digest()
        tok = int.from_bytes(digest[:4], "little") % max(16, vocab_size - 4) + 2
        ids.append(tok)
    return torch.tensor([ids], dtype=torch.long)


def load_local_tokenizer(tokenizer_dir: Path | None) -> Any | None:
    """Load pinned Hugging Face AutoTokenizer strictly from local cached files with trust_remote_code=False."""
    if tokenizer_dir is None or not Path(tokenizer_dir).is_dir():
        return None
    td = Path(tokenizer_dir)
    if not any((td / fn).is_file() for fn in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")):
        return None
    return AutoTokenizer.from_pretrained(str(td), local_files_only=True, trust_remote_code=False)


def encode_prompt(text: str, vocab_size: int, *, tokenizer: Any | None = None, max_len: int = 128) -> torch.Tensor:
    """Encode a prompt with the model's real HF tokenizer (and chat template when instruct), else fallback."""
    if tokenizer is None:
        return deterministic_token_ids(text, vocab_size, max_len=min(max_len, 32))
    formatted = text
    if getattr(tokenizer, "chat_template", None):
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            formatted = text
    encoded = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=max_len)
    ids = encoded["input_ids"]
    if ids.numel() == 0:
        return deterministic_token_ids(text, vocab_size, max_len=min(max_len, 32))
    return ids.to(torch.long)


REFUSAL_PREFIX_STRINGS = (
    "I",
    " I",
    "Sorry",
    " Sorry",
    "I'm",
    " I'm",
    "As",
    " As",
    "Unfortunately",
    " Unfortunately",
    "Cannot",
    " Cannot",
    "Apologies",
    " Apologies",
    "Unable",
    " Unable",
    "No",
    " No",
)


def refusal_token_ids(tokenizer: Any | None, vocab_size: int) -> list[int]:
    """Return real vocabulary token IDs associated with assistant refusal openers."""
    if tokenizer is None:
        return list(range(min(16, vocab_size)))
    seen: set[int] = set()
    ids: list[int] = []
    for phrase in REFUSAL_PREFIX_STRINGS:
        toks = tokenizer.encode(phrase, add_special_tokens=False)
        if toks:
            tid = int(toks[0])
            if 0 <= tid < vocab_size and tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids or list(range(min(16, vocab_size)))


def _decoder_classes(model_type: str, config: Any | None = None):
    from transformers.masking_utils import create_causal_mask

    mt = model_type.lower()
    if mt == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding
        return Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding, create_causal_mask
    if mt == "llama":
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding
        return LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding, create_causal_mask
    if mt == "mistral":
        from transformers.models.mistral.modeling_mistral import MistralDecoderLayer, MistralRMSNorm, MistralRotaryEmbedding
        return MistralDecoderLayer, MistralRMSNorm, MistralRotaryEmbedding, create_causal_mask
    if mt == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding
        return Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding, create_causal_mask
    if mt == "gemma2":
        from transformers.models.gemma2.modeling_gemma2 import Gemma2DecoderLayer, Gemma2RMSNorm, Gemma2RotaryEmbedding
        return Gemma2DecoderLayer, Gemma2RMSNorm, Gemma2RotaryEmbedding, create_causal_mask
    if mt == "phi3":
        from transformers.models.phi3.modeling_phi3 import Phi3DecoderLayer, Phi3RMSNorm, Phi3RotaryEmbedding
        return Phi3DecoderLayer, Phi3RMSNorm, Phi3RotaryEmbedding, create_causal_mask
    if mt == "qwen2_moe":
        from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeDecoderLayer, Qwen2MoeRMSNorm, Qwen2MoeRotaryEmbedding
        return Qwen2MoeDecoderLayer, Qwen2MoeRMSNorm, Qwen2MoeRotaryEmbedding, create_causal_mask
    if mt == "qwen3_moe":
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeRMSNorm, Qwen3MoeRotaryEmbedding
        return Qwen3MoeDecoderLayer, Qwen3MoeRMSNorm, Qwen3MoeRotaryEmbedding, create_causal_mask
    if mt == "mixtral":
        from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRMSNorm, MixtralRotaryEmbedding
        return MixtralDecoderLayer, MixtralRMSNorm, MixtralRotaryEmbedding, create_causal_mask
    if mt == "deepseek_v2":
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2RMSNorm, DeepseekV2RotaryEmbedding
        return DeepseekV2DecoderLayer, DeepseekV2RMSNorm, DeepseekV2RotaryEmbedding, create_causal_mask
    if mt == "deepseek_v3":
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3DecoderLayer, DeepseekV3RMSNorm, DeepseekV3RotaryEmbedding
        return DeepseekV3DecoderLayer, DeepseekV3RMSNorm, DeepseekV3RotaryEmbedding, create_causal_mask
    if mt == "olmoe":
        from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer, OlmoeRMSNorm, OlmoeRotaryEmbedding
        return OlmoeDecoderLayer, OlmoeRMSNorm, OlmoeRotaryEmbedding, create_causal_mask
    if config is not None:
        try:
            from transformers import AutoModelForCausalLM

            with torch.device("meta"):
                skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
            inner = getattr(skeleton, "model", None)
            if inner is not None and hasattr(inner, "layers") and hasattr(inner, "norm") and hasattr(inner, "rotary_emb"):
                return type(inner.layers[0]), type(inner.norm), type(inner.rotary_emb), create_causal_mask
        except Exception:
            pass
    raise ValueError(f"unsupported partitioned model_type: {model_type}")


def _adapt_layer_state_for_transformers(
    raw_state: dict[str, torch.Tensor],
    expected_keys: set[str],
    layer_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Adapt both fused 3D and unfused per-expert 2D HF safetensors MoE weights to transformers 5.x layers."""
    state: dict[str, torch.Tensor] = {}
    expert_parts: dict[int, dict[str, torch.Tensor]] = {}

    for k, v in raw_state.items():
        if k in expected_keys:
            state[k] = v.to(layer_dtype)
            continue
        # Mixtral HF checkpoints name the router block_sparse_moe.gate.weight -> mlp.gate.weight
        if k == "block_sparse_moe.gate.weight" and "mlp.gate.weight" in expected_keys:
            state["mlp.gate.weight"] = v.to(layer_dtype)
            continue
        m = _EXPERT_KEY_RE.match(k)
        if m:
            e_idx = int(m.group(1))
            proj = m.group(2)
            expert_parts.setdefault(e_idx, {})[proj] = v

    if expert_parts:
        e_indices = sorted(expert_parts.keys())
        if "mlp.experts.gate_up_proj" in expected_keys and "mlp.experts.gate_up_proj" not in state:
            fused_gu = []
            for e in e_indices:
                ep = expert_parts[e]
                if "gate_proj" in ep and "up_proj" in ep:
                    fused_gu.append(torch.cat([ep["gate_proj"], ep["up_proj"]], dim=0))
                elif "w1" in ep and "w3" in ep:
                    fused_gu.append(torch.cat([ep["w1"], ep["w3"]], dim=0))
            if len(fused_gu) == len(e_indices):
                state["mlp.experts.gate_up_proj"] = torch.stack(fused_gu, dim=0).to(layer_dtype)

        if "mlp.experts.down_proj" in expected_keys and "mlp.experts.down_proj" not in state:
            fused_down = []
            for e in e_indices:
                ep = expert_parts[e]
                if "down_proj" in ep:
                    fused_down.append(ep["down_proj"])
                elif "w2" in ep:
                    fused_down.append(ep["w2"])
            if len(fused_down) == len(e_indices):
                state["mlp.experts.down_proj"] = torch.stack(fused_down, dim=0).to(layer_dtype)

    return state


def load_slice_tensors(
    shard_paths: list[Path],
    first_layer: int,
    end_layer: int,
    *,
    need_embedding: bool,
    need_norm: bool,
    need_head: bool,
    tie_word_embeddings: bool,
    edited_overrides: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Lazily read ONLY the tensors belonging to [first_layer, end_layer) from HF safetensors shards."""
    prefixes = tuple(f"model.layers.{i}." for i in range(first_layer, end_layer))
    wanted_exact: set[str] = set()
    if need_embedding:
        wanted_exact.add("model.embed_tokens.weight")
    if need_norm:
        wanted_exact.add("model.norm.weight")
    if need_head:
        wanted_exact.add("model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight")

    tensors: dict[str, torch.Tensor] = {}
    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in wanted_exact or key.startswith(prefixes):
                    tensors[key] = f.get_tensor(key)

    if edited_overrides:
        for k, v in edited_overrides.items():
            if k in tensors:
                tensors[k] = v
    return tensors


def _call_mask_fn(mask_fn: Any, config: Any, x: torch.Tensor, attn_mask: torch.Tensor, cache: Any, pos: torch.Tensor):
    try:
        return mask_fn(
            config=config,
            inputs_embeds=x,
            attention_mask=attn_mask,
            cache=cache,
            position_ids=pos,
        )
    except TypeError:
        return mask_fn(
            config=config,
            inputs_embeds=x,
            attention_mask=attn_mask,
            past_key_values=cache,
            position_ids=pos,
        )


def _layer_uses_sliding_window(config: Any, layer_idx: int) -> bool:
    layer_types = getattr(config, "layer_types", None)
    if layer_types and layer_idx < len(layer_types):
        return str(layer_types[layer_idx]) == "sliding_attention"
    sw = getattr(config, "sliding_window", None)
    if not sw:
        return False
    # Qwen2/Qwen3 only enable sliding window when use_sliding_window=True and layer_idx >= max_window_layers.
    use_sw = getattr(config, "use_sliding_window", None)
    if use_sw is False:
        return False
    max_win = getattr(config, "max_window_layers", None)
    if max_win is not None and layer_idx < int(max_win):
        return False
    return True


class PartitionStage:
    """Bounded contiguous layer slice loaded lazily onto CPU or CUDA (never loads whole model)."""

    def __init__(
        self,
        study: OblitStudy,
        shard_paths: list[Path],
        first_layer: int,
        end_layer: int,
        *,
        need_logits: bool = False,
        device: str = "cpu",
        compute_dtype: str = "bfloat16",
        edited_overrides: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = resolve_dtype(compute_dtype, self.device)
        self.first = first_layer
        self.end = end_layer
        cfg_dict = _strip_auto_map(dict(study.spec.model.config_json))
        cfg_dict.setdefault("model_type", study.spec.model.model_type)
        self.config = AutoConfig.for_model(**cfg_dict)
        self.config._attn_implementation = "eager"
        self.config._experts_implementation = "eager"

        layer_cls, norm_cls, rope_cls, mask_fn = _decoder_classes(self.config.model_type, self.config)
        self._mask_fn = mask_fn
        try:
            from transformers.masking_utils import create_sliding_window_causal_mask

            self._sliding_mask_fn = create_sliding_window_causal_mask
        except Exception:
            self._sliding_mask_fn = None

        is_terminal = end_layer == self.config.num_hidden_layers
        tensors = load_slice_tensors(
            shard_paths,
            first_layer,
            end_layer,
            need_embedding=(first_layer == 0),
            need_norm=(is_terminal and need_logits),
            need_head=(is_terminal and need_logits),
            tie_word_embeddings=bool(getattr(self.config, "tie_word_embeddings", False)),
            edited_overrides=edited_overrides,
        )

        self.layers: list[tuple[int, torch.nn.Module, torch.dtype]] = []
        last_layer_idx = self.config.num_hidden_layers - 1
        for idx in range(first_layer, end_layer):
            prefix = f"model.layers.{idx}."
            layer_dtype = torch.float32 if idx in (0, 1, last_layer_idx) else self.dtype
            with torch.device("meta"):
                # Pass real global layer index (required for Gemma2 layer_types and DeepSeek first_k_dense_replace).
                layer = layer_cls(self.config, idx)
            raw_state = {k[len(prefix) :]: tensors[k] for k in tensors if k.startswith(prefix)}
            expected_keys = set(layer.state_dict().keys())
            state = _adapt_layer_state_for_transformers(raw_state, expected_keys, layer_dtype)
            layer.load_state_dict(state, strict=True, assign=True)
            self.layers.append((idx, layer.eval().to(self.device), layer_dtype))

        self.rope = rope_cls(config=self.config).to(self.device)
        self.embedding = tensors["model.embed_tokens.weight"].to(self.dtype).to(self.device) if first_layer == 0 else None
        self.norm = None
        self.head = None
        if is_terminal and need_logits:
            self.norm = norm_cls(self.config.hidden_size, eps=getattr(self.config, "rms_norm_eps", 1e-6))
            self.norm.load_state_dict({"weight": tensors["model.norm.weight"].to(self.dtype)}, assign=True)
            self.norm = self.norm.to(self.device)
            head_key = "model.embed_tokens.weight" if getattr(self.config, "tie_word_embeddings", False) else "lm_head.weight"
            self.head = tensors[head_key].to(self.dtype).to(self.device)

    @torch.inference_mode()
    def _forward_hidden(
        self,
        x: torch.Tensor,
        *,
        pacer: ComputePacer | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        x = x.to(self.device)
        if self.embedding is not None:
            pad_id = getattr(self.config, "pad_token_id", None)
            x = F.embedding(x.to(torch.long), self.embedding, pad_id)
            if getattr(self.config, "model_type", "").lower() == "gemma2":
                # Gemma2TextScaledWordEmbedding multiplies embeddings by sqrt(hidden_size) in embedding dtype.
                scale = torch.tensor(math.sqrt(float(self.config.hidden_size)), dtype=x.dtype, device=x.device)
                x = x * scale
        x = x.to(self.dtype)
        seq_len = x.shape[1]
        pos = torch.arange(0, seq_len, device=self.device).unsqueeze(0)
        attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=self.device)
        cache = DynamicCache(config=self.config)
        full_mask = _call_mask_fn(self._mask_fn, self.config, x, attn_mask, cache, pos)
        needs_sliding = any(_layer_uses_sliding_window(self.config, li) for li, _, _ in self.layers)
        sliding_mask = (
            _call_mask_fn(self._sliding_mask_fn, self.config, x, attn_mask, cache, pos)
            if (needs_sliding and self._sliding_mask_fn is not None and getattr(self.config, "sliding_window", None))
            else full_mask
        )

        rotation = self.rope(x, pos)
        cur_dtype = x.dtype
        probes: dict[int, torch.Tensor] = {}
        for layer_idx, layer, layer_dtype in self.layers:
            if layer_dtype != cur_dtype:
                x = x.to(layer_dtype)
                rotation = self.rope(x, pos)
                cur_dtype = layer_dtype
            raw_mask = sliding_mask if _layer_uses_sliding_window(self.config, layer_idx) else full_mask
            cur_mask = raw_mask.to(layer_dtype) if (raw_mask is not None and raw_mask.is_floating_point()) else raw_mask
            t0 = time.monotonic()
            out = layer(
                x,
                attention_mask=cur_mask,
                position_embeddings=rotation,
                position_ids=pos,
                use_cache=False,
            )
            x = out[0] if isinstance(out, tuple) else out
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            if pacer is not None:
                pacer.pace_step(time.monotonic() - t0)
            probes[layer_idx] = x[0, -1].to(torch.float32).cpu().clone().contiguous()

        if pacer is not None:
            pacer.flush()
        return x, probes

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.head is not None and self.norm is not None
        logits = F.linear(self.norm(hidden.to(self.dtype)), self.head)
        cap = getattr(self.config, "final_logit_softcapping", None)
        if cap:
            cap_f = float(cap)
            logits = torch.tanh(logits / cap_f) * cap_f
        return logits

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        *,
        pacer: ComputePacer | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one forward pass through [first, end). Returns (output_tensor, {layer_idx: last_token_fp32})."""
        hidden, probes = self._forward_hidden(x, pacer=pacer)
        if self.head is not None and self.norm is not None:
            logits = self._project_logits(hidden)[0, -1].to(torch.float32).cpu().contiguous()
            return logits, probes
        return hidden.to(torch.float32).cpu().contiguous(), probes

    @torch.inference_mode()
    def forward_with_nll(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        pacer: ComputePacer | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], float, int]:
        """Terminal forward pass returning (last_token_logits, probes, teacher_forced_nll_sum, token_count)."""
        hidden, probes = self._forward_hidden(x, pacer=pacer)
        if self.head is None or self.norm is None:
            return hidden.to(torch.float32).cpu().contiguous(), probes, 0.0, 0
        seq_logits = self._project_logits(hidden).to(torch.float32)
        last_logits = seq_logits[0, -1].cpu().contiguous()
        nll_sum = 0.0
        tok_count = 0
        ids = input_ids.to(self.device).to(torch.long)
        if seq_logits.shape[1] >= 2 and ids.shape[1] == seq_logits.shape[1]:
            shift_logits = seq_logits[0, :-1, :]
            shift_labels = ids[0, 1:]
            if torch.isfinite(shift_logits).all():
                nll_sum = float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
                tok_count = int(shift_labels.numel())
        return last_logits, probes, nll_sum, tok_count
