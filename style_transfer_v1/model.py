"""Style-prefix T5: frozen style vector -> m continuous prefix embeddings.

Published reference (TinyStyler ``tinystyler.py``): one ``nn.Linear(768,
d_model)`` projection of a Wegmann style embedding is prepended as a single
encoder input embedding; the attention mask is extended by one; the full T5 is
fine-tuned.  Our generalisation: a configurable projector maps the frozen
128-d GCN vector to ``prefix_length`` embeddings, and training can be
projection-only (Config A) or projection + shared LoRA (Config B).  With
``projector.type="linear"``, ``prefix_length=1``, ``style_dim=768`` and
``trainable="full"`` the module is numerically identical to TinyStyler, which
lets us load the published TinyStyler checkpoint for baselines.

Style injection (``model.injection.type``):
  * ``prefix`` (default): projected style tokens prepended to the encoder input.
  * ``cross_attention``: Flamingo-style gated cross-attention from decoder
    states to ``style_tokens`` projected style vectors, after selected decoder
    blocks; tanh gate initialised at 0, so training starts from the unconditioned model.
  * ``film``: FiLM modulation of decoder block outputs, ``h*(1+gamma) + beta*rms(h)``,
    with zero-initialised heads (identity at start).
Decoder injections run as forward hooks on the T5 decoder blocks, so they act
identically in teacher-forced training and in autoregressive ``generate``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from contextlib import contextmanager

import torch
from torch import nn

from . import console

LORA_PLACEMENTS = {
    # Encoder self-attn, decoder self-attn and decoder cross-attn q/v.
    "all_attention_qv": r".*\.(SelfAttention|EncDecAttention)\.(q|v)$",
    # Decoder cross-attention q/v only (ablation).
    "cross_attention_qv": r"^decoder\.block\.\d+\.layer\.1\.EncDecAttention\.(q|v)$",
}


@dataclass
class ProjectorConfig:
    type: str = "linear"            # "linear" (TinyStyler) or "mlp"
    hidden_dim: int = 1024
    dropout: float = 0.0
    style_normalization: str = "l2"  # "l2" | "none" (GCN trained with cosine)
    style_scale: float = 1.0
    layer_norm: bool = False
    # type "lexical_graph" (style vector = flat lexical author graph, see lexical_graph.py):
    nodes: int = 32                  # word nodes per author graph
    subwords: int = 4                # T5 subword ids stored per node
    base_dim: int = 0                # leading pooled-encoder vector (0 => lexical graph only)
    node_dim: int = 256              # message-passing width
    graph_layers: int = 2
    use_edges: bool = True           # False => nodes only (edge ablation at the model side)


@dataclass
class LoraSettings:
    enabled: bool = False
    rank: int = 16
    alpha: int | None = None         # default 2 * rank
    dropout: float = 0.05
    placement: str = "all_attention_qv"


@dataclass
class InjectionSettings:
    type: str = "prefix"             # "prefix" | "cross_attention" | "film" | "film_nodes"
    style_tokens: int = 4            # cross_attention: size of the style memory
    layers: str = "all"              # decoder blocks: "all" | "every_2" | "upper_half"
    inner_dim: int = 256             # cross_attention width (heads * head_dim)
    heads: int = 4
    film_rank: int = 128             # film: shared bottleneck width
    gate_init: float = 0.0           # cross_attention: tanh gate init (0 => identity)
    # True: the attention output projection starts at zero (identity at start) so the gate can
    # start open (gate_init 1).  With gate_init 0 and a random output projection the projection
    # receives no gradient (it is multiplied by the closed gate) and the gate only sees noise:
    # in s1L_lexgraph_dp4_s1 every gate stayed below 0.02 and the node memory was never used.
    zero_init_output: bool = False


INJECTION_TYPES = ("prefix", "cross_attention", "film", "film_nodes")


def is_style_parameter(name: str) -> bool:
    """Parameters of the style pathway (projector + decoder injection modules)."""
    return name.startswith(("projector.", "style_adapter."))


@dataclass
class StyleModelConfig:
    base_model: str = "google/t5-v1_1-large"
    base_revision: str | None = None
    style_dim: int = 128
    prefix_length: int = 1           # 0 => no-style decoder baseline
    trainable: str = "projection"    # "projection" | "projection+lora" | "full"
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    gradient_checkpointing: bool = False
    # Optional TinyStyler-format checkpoint whose ``model.*`` (T5) weights replace
    # the pretrained base; its ``proj.*`` is discarded (our projector is new).
    backbone_init: str | None = None
    injection: InjectionSettings = field(default_factory=InjectionSettings)

    @classmethod
    def from_dict(cls, value: dict) -> "StyleModelConfig":
        value = dict(value)
        projector = ProjectorConfig(**value.pop("projector", {}))
        lora = LoraSettings(**value.pop("lora", {}))
        injection = InjectionSettings(**value.pop("injection", {}))
        return cls(projector=projector, lora=lora, injection=injection, **value)

    @property
    def style_token_count(self) -> int:
        """Number of projected style vectors (0 => no-style model)."""
        kind = self.injection.type
        if kind not in INJECTION_TYPES:
            raise ValueError(f"unknown injection type {kind}")
        if kind == "prefix":
            return self.prefix_length
        if self.prefix_length:
            raise ValueError("decoder injections are compared without encoder prefix tokens: set prefix_length 0")
        if kind == "film_nodes":   # slot 0: pooled summary for FiLM; slots 1..M: graph nodes for cross-attention
            if self.projector.type != "lexical_graph":
                raise ValueError("film_nodes injection needs projector.type lexical_graph")
            return 1 + self.projector.nodes
        return self.injection.style_tokens if kind == "cross_attention" else 1

    @property
    def uses_style(self) -> bool:
        return self.style_token_count > 0

    def to_dict(self) -> dict:
        return asdict(self)


class StyleProjector(nn.Module):
    def __init__(self, style_dim: int, d_model: int, prefix_length: int, config: ProjectorConfig):
        super().__init__()
        self.prefix_length, self.d_model, self.config = prefix_length, d_model, config
        output = d_model * prefix_length
        if config.type == "linear":
            self.network = nn.Linear(style_dim, output)
        elif config.type == "mlp":
            self.network = nn.Sequential(
                nn.Linear(style_dim, config.hidden_dim), nn.GELU(), nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, output),
            )
        else:
            raise ValueError(f"unknown projector type {config.type}")
        self.norm = nn.LayerNorm(d_model) if config.layer_norm else nn.Identity()

    def forward(self, style: torch.Tensor) -> torch.Tensor:
        if self.config.style_normalization == "l2":
            style = nn.functional.normalize(style, dim=-1)
        style = style * self.config.style_scale
        prefix = self.network(style).view(style.shape[0], self.prefix_length, self.d_model)
        return self.norm(prefix)




def _rms(h: torch.Tensor) -> torch.Tensor:
    return h.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt().to(h.dtype)


def selected_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    if spec == "every_2":
        return [i for i in range(n_layers) if i % 2 == 1]
    if spec == "upper_half":
        return list(range(n_layers // 2, n_layers))
    raise ValueError(f"unknown layer selection {spec}")


class GatedStyleCrossAttention(nn.Module):
    """Decoder states attend to the style memory; gated residual (Flamingo).

    The update is scaled by the per-token RMS of ``h`` so its strength does not
    depend on T5's (large, layer-dependent) hidden-state magnitude.
    """

    def __init__(self, d_model: int, inner_dim: int, heads: int, gate_init: float, zero_init_output: bool = False):
        super().__init__()
        if inner_dim % heads:
            raise ValueError("inner_dim must be divisible by heads")
        self.heads = heads
        self.norm_q, self.norm_kv = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.q, self.k, self.v = (nn.Linear(d_model, inner_dim, bias=False) for _ in range(3))
        self.o = nn.Linear(inner_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        if zero_init_output:
            nn.init.zeros_(self.o.weight)

    def forward(self, h: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        b, t, _ = h.shape
        m = memory.shape[1]
        q = self.q(self.norm_q(h)).view(b, t, self.heads, -1).transpose(1, 2)
        kv = self.norm_kv(memory)
        k = self.k(kv).view(b, m, self.heads, -1).transpose(1, 2)
        v = self.v(kv).view(b, m, self.heads, -1).transpose(1, 2)
        attended = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, -1)
        return h + torch.tanh(self.gate) * self.o(attended).to(h.dtype) * _rms(h)


class StyleFiLM(nn.Module):
    """Per-layer FiLM of decoder block outputs from one pooled style vector."""

    def __init__(self, d_model: int, n_layers: int, rank: int):
        super().__init__()
        self.shared = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, rank), nn.GELU())
        self.heads = nn.ModuleList(nn.Linear(rank, 2 * d_model) for _ in range(n_layers))
        for head in self.heads:  # identity at initialisation
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, h: torch.Tensor, memory: torch.Tensor, slot: int) -> torch.Tensor:
        gamma, beta = self.heads[slot](self.shared(memory[:, 0])).unsqueeze(1).to(h.dtype).chunk(2, dim=-1)
        return h * (1 + gamma) + beta * _rms(h)


class StyleAdapter(nn.Module):
    """Holds the decoder-side injection modules, keyed by decoder block."""

    def __init__(self, settings: InjectionSettings, d_model: int, n_layers: int):
        super().__init__()
        self.type, self.layers = settings.type, selected_layers(settings.layers, n_layers)
        if settings.type in ("cross_attention", "film_nodes"):
            self.blocks = nn.ModuleList(GatedStyleCrossAttention(d_model, settings.inner_dim, settings.heads, settings.gate_init, settings.zero_init_output) for _ in self.layers)
        if settings.type in ("film", "film_nodes"):
            self.film = StyleFiLM(d_model, len(self.layers), settings.film_rank)

    def forward(self, h: torch.Tensor, memory: torch.Tensor, slot: int) -> torch.Tensor:
        if self.type == "cross_attention":
            return self.blocks[slot](h, memory)
        h = self.film(h, memory, slot)                       # pooled summary (slot 0)
        return self.blocks[slot](h, memory[:, 1:]) if self.type == "film_nodes" else h   # + attention over graph nodes

    def gate_values(self) -> list[float]:
        return [float(torch.tanh(block.gate)) for block in self.blocks] if self.type in ("cross_attention", "film_nodes") else []


def _sample_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus sampling from (B, V) logits (same rule as HF TopPLogitsWarper)."""
    if top_p < 1.0:
        ordered, order = logits.sort(dim=-1, descending=False)
        cumulative = ordered.softmax(-1).cumsum(-1)
        remove = cumulative <= (1 - top_p)
        remove[:, -1] = False  # always keep the most likely token
        logits = logits.masked_fill(remove.scatter(1, order, remove), float("-inf"))
    return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)


class StylePrefixT5(nn.Module):
    """Wrap a ``T5ForConditionalGeneration`` with a style prefix.

    ``forward`` and ``generate`` share :meth:`build_encoder_inputs`, so
    conditioning is identical during training and decoding.
    """

    def __init__(self, t5: nn.Module, config: StyleModelConfig):
        super().__init__()
        self.t5, self.config = t5, config
        d_model = t5.config.d_model
        tokens = config.style_token_count
        if tokens > 0 and config.projector.type == "lexical_graph":
            raise NotImplementedError("projector type lexical_graph is not part of this release")
            if self.projector.layout.dim != config.style_dim:
                raise ValueError(f"style_dim {config.style_dim} != lexical graph layout {self.projector.layout.dim}")
        else:
            self.projector = StyleProjector(config.style_dim, d_model, tokens, config.projector) if tokens > 0 else None
        # Decoder-side injection: modules + hooks reading the per-call style memory.
        self.style_adapter, self._style_memory = None, None
        if config.injection.type != "prefix" and tokens > 0:
            if config.gradient_checkpointing:
                raise ValueError("decoder style injection does not support gradient checkpointing (hooks need the style memory at recompute)")
            self.style_adapter = StyleAdapter(config.injection, d_model, len(t5.decoder.block))
            for slot, layer in enumerate(self.style_adapter.layers):
                t5.decoder.block[layer].register_forward_hook(self._decoder_hook(slot))
        self.lora_report: dict | None = None
        if config.trainable == "projection+lora" or config.lora.enabled:
            config.lora.enabled = True
            self.lora_report = apply_lora(self.t5, config.lora)
        self.set_trainable(config.trainable)
        if config.gradient_checkpointing:
            self.t5.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.t5.config.use_cache = False

    # ---------------------------------------------------------------- params
    def set_trainable(self, mode: str) -> None:
        for name, parameter in self.t5.named_parameters():
            if mode == "full":
                parameter.requires_grad_(True)
            else:
                parameter.requires_grad_("lora_" in name and mode == "projection+lora")
        if self.projector is not None:
            self.projector.requires_grad_(True)
        if self.style_adapter is not None:
            self.style_adapter.requires_grad_(True)
        if mode not in {"projection", "projection+lora", "full"}:
            raise ValueError(f"unknown trainable mode {mode}")

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        if self.config.trainable == "full":
            return {key: value.detach().cpu() for key, value in self.state_dict().items()}
        # Trainable weights plus frozen LoRA (e.g. a decoder frozen after task adaptation):
        # LoRA is not part of the pretrained base, so it must always be stored.
        names = {name for name, parameter in self.named_parameters() if parameter.requires_grad or "lora_" in name}
        return {key: value.detach().cpu() for key, value in self.state_dict().items() if key in names}

    def parameter_report(self) -> dict:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        projector = sum(parameter.numel() for parameter in self.projector.parameters()) if self.projector else 0
        adapter = sum(parameter.numel() for parameter in self.style_adapter.parameters()) if self.style_adapter else 0
        lora = sum(parameter.numel() for name, parameter in self.t5.named_parameters() if "lora_" in name)
        lora_trainable = sum(parameter.numel() for name, parameter in self.t5.named_parameters() if "lora_" in name and parameter.requires_grad)
        return {"total": total, "trainable": trainable, "projector": projector, "style_adapter": adapter, "lora": lora, "lora_trainable": lora_trainable,
                "injection": self.config.injection.type, "trainable_fraction": trainable / max(total, 1), "lora_report": self.lora_report}

    # ------------------------------------------------------------- core path
    def project_style(self, style: torch.Tensor, device) -> torch.Tensor:
        """(B, style_dim) -> (B, style_token_count, d_model)."""
        if style is None:
            raise ValueError("this model requires a style vector")
        return self.projector(style.to(device=device, dtype=self.projector_dtype))

    def _decoder_hook(self, slot: int):
        def hook(module, args, output):
            memory = self._style_memory
            if memory is None:
                raise RuntimeError("decoder style injection called without a style memory (use model.forward / model.generate)")
            h = output[0]
            if memory.shape[0] != h.shape[0]:  # generate() expands beams / samples with repeat_interleave
                memory = memory.repeat_interleave(h.shape[0] // memory.shape[0], dim=0)
            return (self.style_adapter(h, memory, slot),) + tuple(output[1:])
        return hook

    @contextmanager
    def style_memory(self, style, device):
        """Expose the projected style to the decoder hooks for one call."""
        if self.style_adapter is None:
            yield
            return
        self._style_memory = self.project_style(style, device)
        try:
            yield
        finally:
            self._style_memory = None

    def build_encoder_inputs(self, input_ids, attention_mask, style=None):
        embeds = self.t5.get_input_embeddings()(input_ids)
        if self.projector is None or self.style_adapter is not None:
            return embeds, attention_mask
        prefix = self.project_style(style, embeds.device).to(embeds.dtype)
        mask = torch.ones(attention_mask.shape[0], self.config.prefix_length, dtype=attention_mask.dtype, device=attention_mask.device)
        return torch.cat([prefix, embeds], dim=1), torch.cat([mask, attention_mask], dim=1)

    @property
    def projector_dtype(self):
        return next(self.projector.parameters()).dtype

    def forward(self, input_ids, attention_mask, style=None, labels=None, **kwargs):
        embeds, mask = self.build_encoder_inputs(input_ids, attention_mask, style)
        with self.style_memory(style, embeds.device):
            return self.t5(inputs_embeds=embeds, attention_mask=mask, labels=labels, **kwargs)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, style=None, guidance_scale: float = 1.0, guidance_reference=None, **generation_kwargs):
        """Decode; ``guidance_scale != 1`` switches to style-guided decoding (see :meth:`generate_guided`)."""
        if guidance_scale != 1.0:
            return self.generate_guided(input_ids, attention_mask, style, guidance_reference, guidance_scale, **generation_kwargs)
        embeds, mask = self.build_encoder_inputs(input_ids, attention_mask, style)
        with self.style_memory(style, embeds.device):
            return self.t5.generate(inputs_embeds=embeds, attention_mask=mask, **generation_kwargs)

    @torch.no_grad()
    def generate_guided(self, input_ids, attention_mask, style, reference, scale: float, max_new_tokens: int = 80, do_sample: bool = True,
                        top_p: float = 1.0, temperature: float = 1.0, num_beams: int = 1, num_return_sequences: int = 1):
        """Style guidance (classifier-free-guidance style) for author conditioning.

        Each step scores the next token under the target style and under a
        reference style (e.g. the mean training style = "average author") in one
        doubled batch, and decodes from ``log p_ref + scale * (log p_style - log p_ref)``.
        ``scale = 1`` is ordinary conditional decoding; ``scale > 1`` amplifies what
        the style vector changes relative to the average author.
        """
        if self.projector is None or style is None or reference is None:
            raise ValueError("style-guided decoding needs a style model, a style and a reference style")
        if num_beams != 1 or num_return_sequences != 1:
            raise ValueError("style-guided decoding supports num_beams=1, num_return_sequences=1")
        batch = input_ids.shape[0]
        reference = reference.to(device=style.device, dtype=style.dtype).reshape(-1, style.shape[-1]).expand(batch, -1)
        styles = torch.cat([style, reference])
        embeds, mask = self.build_encoder_inputs(torch.cat([input_ids, input_ids]), torch.cat([attention_mask, attention_mask]), styles)
        config = self.t5.config
        tokens = torch.full((batch, 1), config.decoder_start_token_id, dtype=torch.long, device=input_ids.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
        with self.style_memory(styles, embeds.device):
            encoder_outputs = self.t5.encoder(inputs_embeds=embeds, attention_mask=mask)
            past, step_input = None, tokens
            for _ in range(max_new_tokens):
                output = self.t5(encoder_outputs=encoder_outputs, attention_mask=mask, decoder_input_ids=torch.cat([step_input, step_input]), past_key_values=past, use_cache=True)
                past = output.past_key_values
                log_probs = output.logits[:, -1].float().log_softmax(-1)
                conditional, unconditional = log_probs[:batch], log_probs[batch:]
                guided = unconditional + scale * (conditional - unconditional)
                if do_sample:
                    next_token = _sample_top_p(guided / temperature, top_p)
                else:
                    next_token = guided.argmax(-1)
                next_token = torch.where(finished, torch.full_like(next_token, config.pad_token_id), next_token)
                tokens = torch.cat([tokens, next_token[:, None]], dim=1)
                finished |= next_token == config.eos_token_id
                if bool(finished.all()):
                    break
                step_input = next_token[:, None]
        return tokens

    def sequence_nll(self, input_ids, attention_mask, labels, style=None) -> torch.Tensor:
        """Per-example mean token NLL; ``-100`` label positions are ignored."""
        logits = self.forward(input_ids, attention_mask, style=style, labels=labels).logits.float()
        losses = nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
        counts = (labels != -100).sum(1).clamp_min(1)
        return losses.sum(1) / counts


# --------------------------------------------------------------------------- #
# LoRA (shared across all authors; never author-specific)
# --------------------------------------------------------------------------- #
def lora_target_names(model: nn.Module, placement: str) -> list[str]:
    pattern = re.compile(LORA_PLACEMENTS[placement])
    return sorted(name for name, module in model.named_modules() if isinstance(module, nn.Linear) and pattern.match(name))


def apply_lora(model: nn.Module, settings: LoraSettings) -> dict:
    """Inject LoRA in place and verify the exact set of wrapped modules."""
    from peft import LoraConfig, inject_adapter_in_model
    if settings.placement not in LORA_PLACEMENTS:
        raise ValueError(f"unknown LoRA placement {settings.placement}")
    expected = lora_target_names(model, settings.placement)
    if not expected:
        raise RuntimeError("LoRA target pattern matched no modules")
    alpha = settings.alpha if settings.alpha is not None else 2 * settings.rank
    config = LoraConfig(r=settings.rank, lora_alpha=alpha, lora_dropout=settings.dropout, target_modules=expected, bias="none")
    inject_adapter_in_model(config, model)
    wrapped = sorted(name for name, module in model.named_modules() if hasattr(module, "lora_A") and isinstance(getattr(module, "lora_A"), nn.ModuleDict))
    if wrapped != expected:
        raise RuntimeError(f"LoRA wrapped {len(wrapped)} modules, expected {len(expected)}")
    lora_parameters = sum(parameter.numel() for name, parameter in model.named_parameters() if "lora_" in name)
    groups = {"encoder_self": 0, "decoder_self": 0, "decoder_cross": 0}
    for name in wrapped:
        if name.startswith("encoder."):
            groups["encoder_self"] += 1
        elif "EncDecAttention" in name:
            groups["decoder_cross"] += 1
        else:
            groups["decoder_self"] += 1
    return {"rank": settings.rank, "alpha": alpha, "dropout": settings.dropout, "placement": settings.placement, "wrapped_modules": len(wrapped), "module_groups": groups, "lora_parameters": lora_parameters, "first_modules": wrapped[:4]}


# --------------------------------------------------------------------------- #
# Construction and checkpoints
# --------------------------------------------------------------------------- #
def load_base_t5(name: str, revision: str | None = None, dtype: torch.dtype = torch.float32):
    from transformers import T5ForConditionalGeneration
    console.info(f"loading base model {name} …")
    return T5ForConditionalGeneration.from_pretrained(name, revision=revision, dtype=dtype)


def load_backbone_weights(t5: nn.Module, path: str | Path) -> dict:
    """Overwrite ``t5`` with the T5 weights of a TinyStyler-format checkpoint.

    Strict except for the embedding aliases tied to ``shared``; the checkpoint's
    style projection is ignored.  ``weights_only=True`` (untrusted download).
    """
    from .common import resolve_path
    console.info(f"loading backbone weights {path} …")
    state = torch.load(resolve_path(path), map_location="cpu", weights_only=True)
    remapped = remap_tinystyler_state(state)
    del state
    t5_state = {key[len("t5."):]: value for key, value in remapped.items() if key.startswith("t5.")}
    missing, unexpected = t5.load_state_dict(t5_state, strict=False)
    disallowed = [key for key in missing if "t5." + key not in TIED_T5_KEYS]
    if disallowed or unexpected:
        raise RuntimeError(f"backbone key mismatch: missing={disallowed[:5]} unexpected={unexpected[:5]}")
    return {"backbone_init": str(path), "tensors_loaded": len(t5_state), "projection_discarded": any(k.startswith("projector.") for k in remapped)}


def build_model(config: StyleModelConfig, t5=None) -> StylePrefixT5:
    if t5 is None:
        t5 = load_base_t5(config.base_model, config.base_revision)
        if config.backbone_init:
            load_backbone_weights(t5, config.backbone_init)
    return StylePrefixT5(t5, config)


def save_checkpoint(model: StylePrefixT5, path: str | Path, extra: dict | None = None) -> None:
    payload = {"schema_version": 1, "model_config": model.config.to_dict(), "state": model.trainable_state_dict(), "parameter_report": model.parameter_report(), **(extra or {})}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, *, t5=None, device: str = "cpu", override: dict | None = None) -> tuple[StylePrefixT5, dict]:
    """Rebuild base T5 (+LoRA) from the recorded config and load trained weights."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config_dict = payload["model_config"]
    if override:
        from .common import deep_merge
        config_dict = deep_merge(config_dict, override)
    config = StyleModelConfig.from_dict(config_dict)
    model = build_model(config, t5=t5)
    missing, unexpected = model.load_state_dict(payload["state"], strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in checkpoint: {unexpected[:5]}")
    lora_missing = [key for key in missing if "lora_" in key]
    if lora_missing and config.trainable != "full":
        raise RuntimeError(f"checkpoint lacks LoRA weights (would silently use untrained LoRA): {lora_missing[:3]}")
    trained = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    absent = trained & set(missing)
    if absent and config.trainable == payload["model_config"]["trainable"]:
        raise RuntimeError(f"checkpoint lacks trainable weights: {sorted(absent)[:5]}")
    return model.to(device), payload


def load_components(model: StylePrefixT5, path: str | Path, components: list[str]) -> dict:
    """Copy selected weight groups (``lora``, ``projector``) from one of our checkpoints.

    Used for staged training (e.g. freeze a task-adapted LoRA decoder, train a
    new projector).  Every requested weight must exist with the same shape and the
    LoRA settings must match, otherwise this fails instead of loading partially.
    """
    unknown = set(components) - {"lora", "projector"}
    if unknown:
        raise ValueError(f"unknown components {sorted(unknown)}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    source_lora = payload["model_config"]["lora"]
    if "lora" in components:
        mine = model.config.lora
        for key in ("rank", "alpha", "placement"):
            if source_lora.get(key) != getattr(mine, key):
                raise RuntimeError(f"LoRA {key} differs: checkpoint {source_lora.get(key)} vs config {getattr(mine, key)}")
    select = lambda key: ("lora" in components and "lora_" in key) or ("projector" in components and is_style_parameter(key))
    wanted = [key for key in model.state_dict() if select(key)]
    state = payload["state"]
    missing = [key for key in wanted if key not in state]
    mismatched = [key for key in wanted if key in state and state[key].shape != model.state_dict()[key].shape]
    if not wanted or missing or mismatched:
        raise RuntimeError(f"cannot load {components} from {path}: wanted={len(wanted)} missing={missing[:3]} shape_mismatch={mismatched[:3]}")
    model.load_state_dict({key: state[key] for key in wanted}, strict=False)
    return {"init_components_from": str(path), "components": sorted(components), "tensors_loaded": len(wanted), "source_step": payload.get("step")}


TIED_T5_KEYS = ("t5.encoder.embed_tokens.weight", "t5.decoder.embed_tokens.weight")


def remap_tinystyler_state(state: dict) -> dict:
    """Map TinyStyler keys (``model.*`` -> ``t5.*``, ``proj.*`` -> ``projector.network.*``).

    Any other key is an error: silently dropping weights would leave parts of
    the baseline randomly initialised.
    """
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise RuntimeError("TinyStyler checkpoint is not a flat tensor state dict")
    remapped, unknown = {}, []
    for key, value in state.items():
        key = key.replace("module.", "", 1) if key.startswith("module.") else key
        if key.startswith("model."):
            remapped["t5." + key[len("model."):]] = value
        elif key.startswith("proj."):
            remapped["projector.network." + key[len("proj."):]] = value
        else:
            unknown.append(key)
    if unknown:
        raise RuntimeError(f"unrecognised TinyStyler keys: {unknown[:5]}")
    return remapped


