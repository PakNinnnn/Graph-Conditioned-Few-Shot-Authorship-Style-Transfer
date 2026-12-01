"""PEGASUS paraphrase neutralizer (TinyStyler reference implementation).

Published settings (TinyStyler ``data/generate_paraphrases.py``):
``tuner007/pegasus_paraphrase``, nucleus sampling, top_p=0.8, temperature=1.5,
max input/output length 60, inputs longer than 60 tokens skipped.  We keep
those defaults and add: deterministic per-batch seeds, recorded truncation
flags, and resumable batch-indexed output.

``granularity``:
  ``segment``  paraphrase the whole input at once (TinyStyler).  On Blog
               segments of 2-4 sentences PEGASUS (trained on single sentences)
               merges/drops clauses: probe dev_v1 kept only ~30% of pairs and
               accepted pairs had median MIS 0.65.
  ``sentence`` (our modification) split the input into sentences, paraphrase
               each one and re-join them in order.  Candidate j of a text is
               the concatenation of candidate j of each of its sentences.

``canonicalize`` (our modification): rule-based surface normalisation of every
paraphrase (expand contractions, "i" -> "I", sentence-initial capitals,
collapse "..."/"!!"/"??", shorten letter elongations, drop emoticons).  On
dev_v2 a paraphrase still contracted 70% of the time when the original did vs
29% when it did not, i.e. the input leaked the author's contraction habit.
After canonicalisation these features are constant in every input, so the
decoder can only recover them from the style vector.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

import torch

from . import console

from .common import sha256_text, stable_seed


@dataclass
class NeutralizerConfig:
    model_name: str = "tuner007/pegasus_paraphrase"
    revision: str | None = None
    max_input_tokens: int = 60
    max_output_tokens: int = 60
    do_sample: bool = True
    top_p: float = 0.8
    temperature: float = 1.5
    num_beams: int = 1
    num_return_sequences: int = 1
    batch_size: int = 64
    seed: int = 20261104
    precision: str = "fp32"
    granularity: str = "segment"  # "segment" (TinyStyler) or "sentence"
    canonicalize: bool = False

    def fingerprint(self) -> str:
        fields = asdict(self)
        # Keep fingerprints of pre-existing runs unchanged when new options are at their defaults.
        if fields["granularity"] == "segment":
            fields.pop("granularity")
        if not fields["canonicalize"]:
            fields.pop("canonicalize")
        return sha256_text(json.dumps(fields, sort_keys=True))[:16]


# --- canonical surface form -------------------------------------------------
_IRREGULAR = {"won't": "will not", "can't": "cannot", "shan't": "shall not", "ain't": "is not",
              "let's": "let us", "y'all": "you all", "i'm": "I am", "it's": "it is", "that's": "that is",
              "there's": "there is", "here's": "here is", "what's": "what is", "who's": "who is",
              "where's": "where is", "how's": "how is", "he's": "he is", "she's": "she is"}
_SUFFIXES = (("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'d", " would"), ("'m", " am"))
# 'd before a past participle / "better" means "had" ("they'd said", "you'd better").
_HAD_D = re.compile(r"\b([A-Za-z]+)'d(\s+(?:not\s+|never\s+|already\s+|just\s+)?(?:\w+ed|been|got|gotten|gone|done|had|made|said|seen|known|told|thought|left|come|become|taken|given|written|heard|felt|found|lost|kept|better)\b)", re.IGNORECASE)
# Unambiguous informal spellings -> standard forms.
_SLANG = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "kinda": "kind of", "sorta": "sort of",
          "dunno": "do not know", "cuz": "because", "coz": "because", "thx": "thanks",
          "pls": "please", "plz": "please", "ppl": "people", "b4": "before", "tho": "though", "thru": "through"}
_SLANG_RE = re.compile(r"\b(" + "|".join(_SLANG) + r")\b", re.IGNORECASE)
_LOWER_U = re.compile(r"(?<![\w.])u(?![\w.'])")  # lowercase "u" only; keeps "U.S.", "U2"
_ABBREVIATION = re.compile(r"\b(?:(?:[A-Za-z]\.)+|(?:mr|mrs|ms|dr|st|vs|etc|jr|sr|prof)\.)$", re.IGNORECASE)


def _capitalize_sentences(text: str) -> str:
    def upper(match: re.Match) -> str:
        if match.start() and _ABBREVIATION.search(text[: match.start()]):
            return match.group(0)  # "U.S. economy", "Dr. smith" are not sentence starts
        return match.group(1) + match.group(2).upper()
    text = re.sub(r"(?<=[.!?])(\s+)([a-z])", upper, text)
    return text[:1].upper() + text[1:]
_CONTRACTION = re.compile(r"\b[A-Za-z]+(?:n't|'re|'ve|'ll|'d|'m|'s)\b|\by'all\b", re.IGNORECASE)
_EMOTICON = re.compile(r"(?<!\w)(?:[:;=8][-o^']?[)(\]\[dDpP/\\|*]+|<3|\^_*\^|-_+-|\*[a-z ]{1,20}\*)(?!\w)")


def _match_case(source: str, target: str) -> str:
    return target[0].upper() + target[1:] if source[:1].isupper() else target


def _expand(match: re.Match) -> str:
    token = match.group(0)
    lower = token.lower()
    if lower in _IRREGULAR:
        return _match_case(token, _IRREGULAR[lower])
    for suffix, replacement in _SUFFIXES:
        if lower.endswith(suffix):
            return token[: -len(suffix)] + replacement
    return token  # remaining 's is ambiguous (is/has/possessive): keep


def canonicalize_text(text: str) -> str:
    """Deterministic, meaning-preserving surface normalisation (see module docstring)."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("…", "...")
    text = _EMOTICON.sub(" ", text)
    text = _HAD_D.sub(r"\1 had\2", text)
    text = _CONTRACTION.sub(_expand, text)
    text = _SLANG_RE.sub(lambda m: _match_case(m.group(0), _SLANG[m.group(0).lower()]), text)
    text = _LOWER_U.sub("you", text)
    text = re.sub(r"(?<![\w.])i\b(?!\.\w)", "I", text)  # not "i.e."
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"([!?])[!?]+", r"\1", text)
    text = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", text)          # "soooo" -> "soo"
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = " ".join(text.split())
    return _capitalize_sentences(text)


class PegasusNeutralizer:
    def __init__(self, config: NeutralizerConfig, device: str = "cpu"):
        from transformers import PegasusForConditionalGeneration, PegasusTokenizer
        self.config, self.device = config, device
        console.info(f"loading neutralizer {config.model_name} …")
        self.tokenizer = PegasusTokenizer.from_pretrained(config.model_name, revision=config.revision)
        dtype = torch.bfloat16 if config.precision == "bf16" and device != "cpu" else torch.float32
        self.model = PegasusForConditionalGeneration.from_pretrained(config.model_name, revision=config.revision, dtype=dtype).to(device).eval()
        if config.granularity not in ("segment", "sentence"):
            raise ValueError(f"unknown granularity {config.granularity!r}")
        self._splitter = None
        if config.granularity == "sentence":
            import spacy
            self._splitter = spacy.blank("en")  # same rule-based sentencizer as SentenceSegmenter
            self._splitter.add_pipe("sentencizer")

    def sentences(self, text: str) -> list[str]:
        doc = self._splitter(" ".join(text.split()))
        return [span.text.strip() for span in doc.sents if span.text.strip()] or [text]

    def limits(self) -> dict:
        """Context/output limits, recorded once per run for the audit trail."""
        model_config = self.model.config
        return {
            "tokenizer_model_max_length": self.tokenizer.model_max_length,
            "max_position_embeddings": getattr(model_config, "max_position_embeddings", None),
            "config_max_length": getattr(model_config, "max_length", None),
            "configured_max_input_tokens": self.config.max_input_tokens,
            "configured_max_output_tokens": self.config.max_output_tokens,
        }

    def token_length(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    @torch.no_grad()
    def paraphrase_batch(self, texts: list[str], batch_seed: int) -> list[list[dict]]:
        """Return ``num_return_sequences`` candidates per input with flags."""
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(batch_seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(batch_seed)
        try:
            results = self._paraphrase_by_sentence(texts) if self.config.granularity == "sentence" else self._generate(texts)
        finally:
            torch.random.set_rng_state(generator_state)
        if self.config.canonicalize:
            for candidates in results:
                for candidate in candidates:
                    candidate["raw_text"], candidate["text"] = candidate["text"], canonicalize_text(candidate["text"])
        return results

    def _paraphrase_by_sentence(self, texts: list[str]) -> list[list[dict]]:
        """Paraphrase every sentence separately, then re-join per candidate index."""
        per_text = [self.sentences(text) for text in texts]
        flat = [sentence for sentences in per_text for sentence in sentences]
        size = self.config.batch_size
        flat_results = [c for i in range(0, len(flat), size) for c in self._generate(flat[i:i + size])]
        results, cursor = [], 0
        for text, sentences in zip(texts, per_text):
            parts = flat_results[cursor:cursor + len(sentences)]
            cursor += len(sentences)
            candidates = []
            for j in range(self.config.num_return_sequences):
                pieces = [part[j] for part in parts]
                candidates.append({
                    "text": " ".join(piece["text"] for piece in pieces if piece["text"]),
                    "output_tokens": sum(piece["output_tokens"] for piece in pieces),
                    "hit_max_length": any(piece["hit_max_length"] for piece in pieces),
                    "sentences": len(sentences),
                    **({"input_truncated": True} if any(piece.get("input_truncated") for piece in pieces) else {}),
                })
            results.append(candidates)
        return results

    def _generate(self, texts: list[str]) -> list[list[dict]]:
        config = self.config
        lengths = [self.token_length(text) for text in texts]
        batch = self.tokenizer(texts, truncation=True, padding="longest", max_length=config.max_input_tokens, return_tensors="pt").to(self.device)
        output = self.model.generate(
            **batch, max_length=config.max_output_tokens, do_sample=config.do_sample,
            top_p=config.top_p if config.do_sample else None,
            temperature=config.temperature if config.do_sample else None,
            num_beams=config.num_beams, num_return_sequences=config.num_return_sequences,
        )
        decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)
        eos = self.tokenizer.eos_token_id
        results = []
        for index, text in enumerate(texts):
            candidates = []
            for offset in range(config.num_return_sequences):
                row = index * config.num_return_sequences + offset
                ids = output[row].tolist()
                candidates.append({
                    "text": decoded[row].strip(),
                    "output_tokens": sum(1 for token in ids if token != self.tokenizer.pad_token_id),
                    "hit_max_length": eos not in ids,
                })
            results.append(candidates)
            if lengths[index] > config.max_input_tokens:
                for candidate in candidates:
                    candidate["input_truncated"] = True
        return results


def batch_seed(config: NeutralizerConfig, batch_index: int) -> int:
    return stable_seed(config.seed, "neutralizer", config.fingerprint(), batch_index)
