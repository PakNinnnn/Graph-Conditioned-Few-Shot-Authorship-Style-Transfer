"""PAN20 wave P2b: long-text (fiction) structure inside the chunk graph. Shared by the trainer, load_encoder and caching.

Annotation (story level, before chunk preparation)
  dialogue flags   per token: inside a quotation. Quote marks (" “ ”) are paired over the WHOLE story (quotes can cross
                   chunk boundaries) with bounded look-ahead: an opening mark pairs with the next mark if it lies within
                   DLG_WINDOW tokens, otherwise it is a stray mark (no dialogue). Plain parity drifts: half the stories have an
                   odd number of marks (dev check: 298/600). Paired marks count as dialogue.
Augmentation (chunk level, on the prepared Data; relation ids start at L = n_relations + EXTRA_RELATIONS)
  B1a  --dialogue-flag      node input column g.nf = dialogue flag (0 on sentence/post nodes); g.dlg always set
  B1b  --register-edges     seq next/previous between two dialogue tokens -> L+0 / L+1; token<->sentence hierarchy edges of
                            dialogue tokens -> L+2 / L+3; ATTRIBUTION edges (family attr): dependency arcs crossing the quotation
                            boundary with a VERB outside (speech tag, either as head or dependent) <-> inside token, plus the first
                            verb within 4 tokens after / before the quotation (same sentence piece), L+4 / L+5
  B1c  --register-readout   (model) token pools split into narration and dialogue
  B2   --entity-chains real identity-free character-reference edges (family ent) between MENTIONS (alphabetic capitalised proper-noun heads;
                            personal pronouns grouped he / she / they / i) in DIFFERENT sentences:
                              same-key chain  mention -> previous mention with the same key (name string or pronoun group)
                                              type = form (name/pronoun) x role transition (S/O/X -> S/O/X): 18 types
                              referent order  mention -> nearest mention in an earlier sentence (any key)
                                              type = form transition (4) x role transition (9): 36 types
                            names are only used to link, never as features (word-masked encoders never see them)
       --entity-chains shuf same edges and types, mention nodes relabelled by a fixed per-chunk random permutation
"""
from __future__ import annotations

import zlib

import numpy as np
import torch

from style_transfer_v1.relational_encoder_v2 import ATTR, ENT, EXTRA_RELATIONS, FEATURE_NAMES, HIER, SEQ, _dependency_tree, _sentence_members

DLG_WINDOW = 100
TAG_WINDOW = 4                                            # speech-tag search window around a quotation
QUOTES = {'"', "“", "”"}
PRON = {**{w: "he" for w in ("he", "him", "his", "himself")}, **{w: "she" for w in ("she", "her", "hers", "herself")},
        **{w: "they" for w in ("they", "them", "their", "theirs", "themselves")}, **{w: "i" for w in ("i", "me", "my", "mine", "myself")}}
PROPN_ID = 194                                            # node label POS:PROPN in the shared vocabulary
ROLE_S = {"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"}
ROLE_O = {"dobj", "iobj", "dative", "pobj", "attr", "oprd"}
SAME_KEY, REFERENT = 0, 18                                # type offsets inside the entity block (18 + 36 = 54 types)
N_ENT = 54
LONGTEXT_RELATIONS = 6 + 2 * N_ENT                        # register (4) + attribution (2) + entity forward / backward
LABEL_ID = {"next": 45, "previous": 47, "sentence_to_token": 93, "token_to_sentence": 94}
VERB = FEATURE_NAMES.index("VERB") - 26


def options(a):
    """Long-text options of a run (args dict); absent keys = pre-P2b run."""
    return {"dialogue_flag": a.get("dialogue_flag", False), "register_edges": a.get("register_edges", False),
            "register_readout": a.get("register_readout", False), "entity_chains": a.get("entity_chains", "none"),
            "chunk_tokens": a.get("chunk_tokens", 400)}


def active(o):
    return o["dialogue_flag"] or o["register_edges"] or o["register_readout"] or o["entity_chains"] != "none"


def model_kwargs(o, edges):
    """Extra encoder kwargs and the model's edge families for options o (edges = base families from --edges)."""
    fams = list(edges) + (["attr"] if o["register_edges"] else []) + (["ent"] if o["entity_chains"] != "none" else [])
    kw = {"node_extra": int(o["dialogue_flag"]), "register_readout": o["register_readout"],
          "longtext_relations": LONGTEXT_RELATIONS if (o["register_edges"] or o["entity_chains"] != "none") else 0}
    return kw, fams


def annotate(stories):
    """Adds rec['dlg'] (bool per token) to every chunk; pairing runs over the whole story."""
    for s in stories:
        toks = [t for c in s["chunks"] for t in c["tokens"]]
        flag = np.zeros(len(toks), bool)
        qs = [i for i, t in enumerate(toks) if t in QUOTES]
        k = 0
        while k < len(qs):
            if k + 1 < len(qs) and qs[k + 1] - qs[k] <= DLG_WINDOW:
                flag[qs[k]:qs[k + 1] + 1] = True; k += 2
            else:
                k += 1                                    # stray mark
        o = 0
        for c in s["chunks"]:
            c["dlg"] = flag[o:o + len(c["tokens"])]; o += len(c["tokens"])
    return stories


def _role(label):
    return 0 if label in ROLE_S else 1 if label in ROLE_O else 2


def _mentions(rec, head, label):
    """token index -> (key, form 0 name / 1 pronoun, role) for proper-noun heads and grouped personal pronouns."""
    out = {}
    for i, t in enumerate(rec["tokens"]):
        lt = t.lower()
        if lt in PRON:
            out[i] = ("p:" + PRON[lt], 1, _role(label.get(i, "")))
        elif int(rec["node_id"][i]) == PROPN_ID and t.isalpha() and t[0].isupper() and not (label.get(i) == "compound" and int(rec["node_id"][head.get(i, i)]) == PROPN_ID):
            out[i] = ("n:" + lt, 0, _role(label.get(i, "")))
    return out


def entity_edges(rec, edge_labels, base, shuffle=False):
    head, label = _dependency_tree(rec, edge_labels)
    sent_of = {t: k for k, (_, toks) in enumerate(sorted(_sentence_members(rec, edge_labels).items())) for t in toks}
    men = _mentions(rec, head, label)
    order = sorted(m for m in men if m in sent_of)
    e, ty = [], []
    last_key, prev_sent_last, cur_sent, cur_last = {}, None, None, None
    for m in order:
        key, form, role = men[m]
        s = sent_of[m]
        if s != cur_sent:                                 # entering a new sentence: the latest mention so far is "earlier"
            prev_sent_last, cur_sent = (cur_last if cur_last is not None else prev_sent_last), s
        if key in last_key and sent_of[last_key[key]] < s:
            p = last_key[key]
            e.append((p, m)); ty.append(SAME_KEY + form * 9 + men[p][2] * 3 + role)
        if prev_sent_last is not None:
            p = prev_sent_last
            e.append((p, m)); ty.append(REFERENT + (men[p][1] * 2 + form) * 9 + men[p][2] * 3 + role)
        last_key[key], cur_last = m, m
    if not e:
        return np.zeros((2, 0), np.int64), np.zeros(0, np.int64)
    e = np.array(e, np.int64).T
    if shuffle:                                           # relabel mention nodes by a fixed per-chunk permutation
        ids = np.array(order)
        rng = np.random.default_rng(zlib.crc32(" ".join(rec["tokens"][:64]).encode()))
        remap = dict(zip(ids.tolist(), rng.permutation(ids).tolist()))
        e = np.vectorize(remap.get)(e)
    ty = np.array(ty, np.int64)
    return np.concatenate([e, e[::-1]], 1), np.concatenate([base + 6 + ty, base + 6 + N_ENT + ty])


def attribution_edges(rec, dlg, edge_labels, base):
    """Dependency arcs crossing a quotation boundary whose OUTSIDE endpoint is a verb (speech tag): spaCy attaches the tag
    either as head of the quotation ("said" -ccomp-> quote) or as its dependent (quote root -parataxis-> "said").
    Edge direction: verb -> quotation token (L+4), back (L+5). Punctuation arcs and quote marks are ignored."""
    head, label = _dependency_tree(rec, edge_labels)
    upos = rec["x"][:, 26:43]
    is_verb = lambda i: upos[i].sum() > 0 and int(upos[i].argmax()) == VERB
    e = set()
    for t, h in head.items():
        if label[t] == "punct" or rec["tokens"][t] in QUOTES or rec["tokens"][h] in QUOTES or dlg[t] == dlg[h]:
            continue
        inside, outside = (t, h) if dlg[t] else (h, t)
        if is_verb(outside):
            e.add((outside, inside))
    # adjacency: spaCy often splits the sentence at the closing mark ('"Hello," | he said.'), so no arc crosses it. First verb
    # within TAG_WINDOW tokens after the closing mark (or before the opening mark), not crossing '.', '!', '?' or a quote
    # mark -> linked to the quotation's last (first) content token.
    toks, n = rec["tokens"], len(rec["tokens"])
    runs, i = [], 0
    while i < n:
        if dlg[i]:
            j = i
            while j + 1 < n and dlg[j + 1]:
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    stop = lambda k: toks[k] in QUOTES or toks[k] in (".", "!", "?") or dlg[k]
    for a, b in runs:
        content = [k for k in range(a, b + 1) if toks[k] not in QUOTES]
        if not content:
            continue
        for rng_, anchor in ((range(b + 1, min(n, b + 1 + TAG_WINDOW)), content[-1]), (range(a - 1, max(-1, a - 1 - TAG_WINDOW), -1), content[0])):
            for k in rng_:
                if stop(k):
                    break
                if is_verb(k):
                    e.add((k, anchor)); break
    if not e:
        return np.zeros((2, 0), np.int64), np.zeros(0, np.int64)
    e = np.array(sorted(e), np.int64).T
    return np.concatenate([e, e[::-1]], 1), np.concatenate([np.full(e.shape[1], base + 4), np.full(e.shape[1], base + 5)])


def augment(d, rec, o, edge_labels):
    """Prepared Data d of chunk record rec (annotated) -> Data with the long-text options o applied."""
    n, n_tok = d.x.shape[0], len(rec["tokens"])
    base = len(edge_labels) + EXTRA_RELATIONS
    dlg = np.zeros(n, bool)
    dlg[:n_tok] = rec["dlg"]
    d.dlg = torch.from_numpy(dlg)
    if o["dialogue_flag"]:
        d.nf = torch.from_numpy(dlg.astype(np.float32))[:, None]
    add_e, add_t, add_f = [], [], []
    if o["register_edges"]:
        src, dst = d.edge_index
        et, ef = d.edge_type.clone(), d.edge_family
        dl = d.dlg
        both = (ef == SEQ) & dl[src] & dl[dst]
        et[both & (et == LABEL_ID["next"])] = base + 0
        et[both & (et == LABEL_ID["previous"])] = base + 1
        et[(ef == HIER) & (et == LABEL_ID["token_to_sentence"]) & dl[src]] = base + 2
        et[(ef == HIER) & (et == LABEL_ID["sentence_to_token"]) & dl[dst]] = base + 3
        d.edge_type = et
        e, t = attribution_edges(rec, rec["dlg"], edge_labels, base)
        add_e.append(e); add_t.append(t); add_f.append(np.full(len(t), ATTR))
    if o["entity_chains"] != "none":
        e, t = entity_edges(rec, edge_labels, base, shuffle=o["entity_chains"] == "shuf")
        add_e.append(e); add_t.append(t); add_f.append(np.full(len(t), ENT))
    if add_e:
        e, t, f = np.concatenate(add_e, 1), np.concatenate(add_t), np.concatenate(add_f)
        d.edge_index = torch.cat([d.edge_index, torch.from_numpy(e)], 1)
        d.edge_type = torch.cat([d.edge_type, torch.from_numpy(t)])
        d.edge_family = torch.cat([d.edge_family, torch.from_numpy(f.astype(np.int64))])
        d.edge_attr = torch.ones(d.edge_index.shape[1], 3)
    return d


def make_prep(a, words, chars, edge_labels, ft):
    """Chunk record -> Data for a run's args dict a (pre-P2b runs: plain prepare_record)."""
    from style_transfer_v1.relational_encoder_v2 import prepare_record
    o = options(a)
    edges = sorted(a["edges"]) if a["mixer"] == "graph" else []
    base = lambda c: prepare_record(c, edges=edges, words=words, chars=chars, edge_labels=edge_labels, ft_index=ft["index"] if ft else None,
                                    token_sentence=a["mixer"].startswith("hier_transformer"))
    if not active(o):
        return base
    return lambda c: augment(base(c), c, o, edge_labels)
