"""Phase B wave 1: configurable relational style encoder (information x relations x depth).

Node information (``lexical``):
  none        delexicalised labels + 43 features (as before)
  word        + learned embedding of the lower-cased word (training-fitted vocabulary, UNK for the rest)
  char        + mean of hashed character 2-4-gram embeddings of the surface form (case kept: spelling,
              elongation, capitalisation, emoticons)
  word+char   both
Relations (``edges``, any subset): dep (dependency arcs, both directions), hier (token<->sentence<->post),
  seq (adjacent tokens, next/previous), sent (adjacent sentences, next/previous; new relation ids).
Messages: ``relgate`` (relation-gated, joint normalisation) or ``endpoint`` (token-token families use an
  MLP over [h_src || h_dst || e_rel] with a per-edge sigmoid gate; every family is averaged separately and
  mixed with learned per-channel weights). ``layers`` sets the number of hops.
Readout: ``moments`` (token mean/std/max, sentence mean/std, post) or ``edge`` (+ mean/std of an
  MLP over [h_head || h_dep || e_rel] for forward dependency arcs).
Sentence/post organisation (step 2, ``edges``):
  disc    adjacent sentences, relation typed by the discourse connective opening the second sentence
          (PDTB level-1 class: comparison / contingency / expansion / temporal, or none); replaces plain ``sent``
  clause  clause level between tokens and sentences: one node per clause (head = sentence root, or a token whose
          arc is clausal: advcl, ccomp, xcomp, relcl, acl, csubj(pass), parataxis, or a verbal conj); edges
          token<->clause, clause<->sentence, subordinate<->governing clause; node carries a clause-type embedding
Syntax that linear order cannot supply (``syntax``, any subset; wave 8; computed after any scrambling, so the
scrambled control loses them too):
  arcgeo  signed head->dependent distance bucket on every dependency arc (dependency length and direction)
  tree    7 token features: log depth, log #left / #right dependents, log subtree size, is-root,
          log |head distance|, head direction
  sngram  hashed syntactic bigram on every dependency arc: (label of the head's own arc, arc label,
          UPOS of head, UPOS of dependent)  [Sidorov et al. syntactic n-grams]
Arc embeddings are added to the relation embedding in endpoint messages and in the edge readout.
"""
from __future__ import annotations

import hashlib
import random
import zlib
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from .relation_conv import RelationConv
from .graph_text_data import FEATURE_NAMES

SEQ, DEP, HIER, SENT, SKIP, DISC, CLAUSE, REP, ATTR, ENT = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
FAMILY = {"seq": SEQ, "dep": DEP, "hier": HIER, "sent": SENT, "skip": SKIP, "disc": DISC, "clause": CLAUSE, "rep": REP,
          "attr": ATTR, "ent": ENT}        # attr / ent: PAN long-text families (longtext.py), added after prepare_record
# relation ids after the parsed labels: +0/1 sentence next/previous; +2..5 skip +2/+3 fwd/bwd;
# +6..10 / +11..15 discourse-typed sentence next / previous (5 classes); +16..21 clause level (see prepare_record);
# +22..25 repetition: function-word repeat back / forward, content-word repeat back / forward
EXTRA_RELATIONS = 26
DISC_CLASSES = ("none", "comparison", "contingency", "expansion", "temporal")
_C, _G, _E, _T = 1, 2, 3, 4
CONNECTIVES = {   # sentence-initial explicit connectives -> PDTB level-1 class (ambiguous items assigned their dominant sense)
    **{w: _C for w in ("but", "however", "although", "though", "yet", "whereas", "nevertheless", "nonetheless", "still",
                       "instead", "otherwise", "conversely", "on the other hand", "in contrast", "even so", "unlike")},
    **{w: _G for w in ("because", "so", "therefore", "thus", "hence", "since", "if", "unless", "consequently",
                       "as a result", "accordingly", "so that", "in that case")},
    **{w: _E for w in ("and", "also", "moreover", "furthermore", "in addition", "besides", "for example", "for instance",
                       "indeed", "in fact", "or", "plus", "anyway", "actually", "additionally", "likewise", "similarly",
                       "in other words", "that is", "specifically", "overall", "in general", "basically")},
    **{w: _T for w in ("then", "after", "afterwards", "before", "when", "meanwhile", "later", "finally", "until", "once",
                       "next", "first", "now", "eventually", "soon", "previously", "at first", "at last", "lastly")},
}
CLAUSAL = {"advcl", "ccomp", "xcomp", "relcl", "acl", "csubj", "csubjpass", "parataxis"}
# no-graph sequence controls: name -> (SequenceMixerLayer kind, nested)
POS_INITS = ("normal", "small", "none")   # position embeddings of the sequence mixers: N(0,1) (legacy, waves 11-12), N(0,0.02), absent
MIXERS = {"transformer": ("flat", False), "hier_transformer": ("hier", False), "transformer_nested": ("flat", True),
          "hier_transformer_nested": ("hier", True), "local_attention": ("local", True), "conv": ("conv", True)}
MAX_TOKENS, MAX_SENTENCES = 400, 128                      # posts are capped at 400 tokens; max 78 sentences seen
CLAUSE_TYPES = ("main", "advcl", "ccomp", "xcomp", "relcl", "acl", "csubj", "csubjpass", "parataxis", "conj")
CHAR_BUCKETS, CHAR_PER_TOKEN = 32768, 20
ARC_BINS = (1, 2, 3, 4, 6, 9, 14)                     # |d| upper bounds of buckets 1..7; bucket 8 = 15+
SN_BUCKETS, TREE_FEATURES = 16384, 7
UPOS = FEATURE_NAMES[26:43]


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def fit_word_vocabulary(token_lists, size=20000, min_posts=5):
    df = Counter()
    for tokens in token_lists:
        df.update({t.lower() for t in tokens})
    # ties broken alphabetically: set iteration order (hash-seeded per process) used to decide them
    words = [w for w, c in sorted(df.items(), key=lambda x: (-x[1], x[0])) if c >= min_posts][:size]
    return {w: i + 2 for i, w in enumerate(words)}            # 0 = non-token node, 1 = unknown word


class CharHasher:
    def __init__(self):
        self.cache = {}

    def __call__(self, text):
        ids = self.cache.get(text)
        if ids is None:
            s = f"<{text}>"
            grams = [s[i:i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1)][:CHAR_PER_TOKEN]
            ids = [zlib.crc32(g.encode()) % (CHAR_BUCKETS - 1) + 1 for g in grams]
            ids += [0] * (CHAR_PER_TOKEN - len(ids))
            self.cache[text] = ids
        return ids


def scramble_dependency(rec, edge_labels, tag="phaseB"):
    """Shuffle dependents across forward dependency arcs (reverse arcs follow); label multisets kept."""
    src, dst = rec["edge_index"]
    index = {l: i for i, l in enumerate(edge_labels)}
    lookup = {(int(rec["edge_type"][i]), int(src[i]), int(dst[i])): i for i in np.flatnonzero(rec["edge_family"] == DEP)}
    pairs = []
    for i in np.flatnonzero(rec["edge_family"] == DEP):
        name = edge_labels[int(rec["edge_type"][i])]
        if name.startswith("dep:"):
            j = lookup.get((index.get("rev:" + name[4:], -1), int(dst[i]), int(src[i])))
            if j is not None:
                pairs.append((i, j))
    if len(pairs) < 2:
        return rec
    ei = rec["edge_index"].copy()
    deps = [int(ei[1, i]) for i, _ in pairs]
    random.Random(hashlib.sha256((tag + rec["node_id"].tobytes().hex() + rec["edge_index"].tobytes().hex()).encode()).hexdigest()).shuffle(deps)
    for (i, j), d in zip(pairs, deps):
        ei[1, i] = d; ei[0, j] = d
    out = dict(rec); out["edge_index"] = ei
    return out


def _arc_bin(d):
    b = next((k + 1 for k, ub in enumerate(ARC_BINS) if abs(d) <= ub), len(ARC_BINS) + 1)
    return b if d < 0 else len(ARC_BINS) + 1 + b      # 1..8 dependent left of head, 9..16 right


def syntax_annotations(rec, edge_labels, ei, ef, syntax):
    """Tree-derived annotations from the (possibly scrambled) record. Token node index = linear position.
    Returns per-edge arc bins / syntactic-bigram ids aligned to (ei, ef) and per-node tree features."""
    src, dst = rec["edge_index"]
    n, n_tok = rec["x"].shape[0], len(rec["tokens"])
    head, label = {}, {}
    for i in np.flatnonzero(rec["edge_family"] == DEP):
        name = edge_labels[int(rec["edge_type"][i])]
        if name.startswith("dep:"):
            head[int(dst[i])] = int(src[i]); label[int(dst[i])] = name[4:]
    out = {}
    if "arcgeo" in syntax or "sngram" in syntax:
        pos = rec["x"][:, 26:43].astype(np.float32)
        upos = [UPOS[int(pos[i].argmax())] if pos[i].sum() > 0 else "none" for i in range(n_tok)]
        arc, sn = np.zeros(ei.shape[1], np.int64), np.zeros(ei.shape[1], np.int64)
        for k in np.flatnonzero(ef == DEP):
            a, b = int(ei[0, k]), int(ei[1, k])
            h, d = (a, b) if head.get(b) == a else (b, a)                          # forward or reverse arc
            if head.get(d) != h:
                continue
            arc[k] = _arc_bin(d - h)
            key = f"{label.get(h, 'ROOT')}|{label[d]}|{upos[h]}|{upos[d]}"
            sn[k] = zlib.crc32(key.encode()) % SN_BUCKETS + 1
        if "arcgeo" in syntax:
            out["arc_bin"] = arc
        if "sngram" in syntax:
            out["sn"] = sn
    if "tree" in syntax:
        children = {}
        for d, h in head.items():
            children.setdefault(h, []).append(d)
        tree = np.zeros((n, TREE_FEATURES), np.float32)
        for t in range(n_tok):
            depth, cur, seen = 0, t, {t}                                           # scrambled trees may contain cycles
            while cur in head and head[cur] not in seen and depth < 40:
                cur = head[cur]; seen.add(cur); depth += 1
            size, stack, seen = 0, [t], {t}
            while stack:
                c = stack.pop(); size += 1
                for ch in children.get(c, ()):
                    if ch not in seen:
                        seen.add(ch); stack.append(ch)
            kids = children.get(t, ())
            hd = head[t] - t if t in head else 0
            tree[t] = (np.log1p(depth), np.log1p(sum(k < t for k in kids)), np.log1p(sum(k > t for k in kids)),
                       np.log1p(size), float(t not in head), np.log1p(abs(hd)), float(np.sign(hd)))
        out["tree"] = tree
    return out


def _dependency_tree(rec, edge_labels):
    src, dst = rec["edge_index"]
    head, label = {}, {}
    for i in np.flatnonzero(rec["edge_family"] == DEP):
        name = edge_labels[int(rec["edge_type"][i])]
        if name.startswith("dep:"):
            head[int(dst[i])] = int(src[i]); label[int(dst[i])] = name[4:]
    return head, label


def _sentence_members(rec, edge_labels):
    """sentence node -> sorted token indices (from token_to_sentence hierarchy edges)."""
    src, dst = rec["edge_index"]
    members = {}
    for i in np.flatnonzero(rec["edge_family"] == HIER):
        if edge_labels[int(rec["edge_type"][i])] == "token_to_sentence":
            members.setdefault(int(dst[i]), []).append(int(src[i]))
    return {k: sorted(v) for k, v in members.items()}


def _connective_class(rec, toks):
    """Class of the explicit connective opening a sentence (leading punctuation skipped); 0 = none."""
    words = [rec["tokens"][t].lower() for t in toks if rec["x"][t, 6] == 0][:4]
    for n in (4, 3, 2, 1):
        if len(words) >= n and " ".join(words[:n]) in CONNECTIVES:
            return CONNECTIVES[" ".join(words[:n])]
    return 0


def organisation_structure(rec, edge_labels, edges, n_relations):
    """Step-2 additions: discourse-typed sentence edges and clause nodes/edges. Returns new edges (ei, et, ef) and
    clause node info (count, ctype, position, log size)."""
    add_e, add_t, add_f = [], [], []
    members = _sentence_members(rec, edge_labels)
    sent_nodes = np.flatnonzero(rec["x"][:, 7].astype(np.float32) > 0)
    if "disc" in edges:
        for a, b in zip(sent_nodes[:-1], sent_nodes[1:]):
            c = _connective_class(rec, members.get(int(b), []))
            add_e += [(a, b), (b, a)]; add_t += [n_relations + 6 + c, n_relations + 11 + c]; add_f += [DISC, DISC]
    clauses = {"count": 0, "ctype": [], "position": [], "size": []}
    if "clause" in edges:
        head, label = _dependency_tree(rec, edge_labels)
        n_tok, n = len(rec["tokens"]), rec["x"].shape[0]
        upos = rec["x"][:, 26:43]
        verbal = {FEATURE_NAMES.index("VERB") - 26, FEATURE_NAMES.index("AUX") - 26}
        is_head = lambda t: t not in head or label[t] in CLAUSAL or (label[t] == "conj" and int(upos[t].argmax()) in verbal and upos[t].sum() > 0)
        def clause_of(t):
            seen = {t}
            while not is_head(t) and head[t] not in seen:
                t = head[t]; seen.add(t)
            return t
        sent_of = {t: s for s, toks in members.items() for t in toks}
        owner = {t: clause_of(t) for t in range(n_tok)}
        heads = sorted(set(owner.values()))
        node = {h: n + i for i, h in enumerate(heads)}
        size = Counter(owner.values())
        for t, h in owner.items():
            add_e += [(t, node[h]), (node[h], t)]; add_t += [n_relations + 16, n_relations + 17]; add_f += [CLAUSE, CLAUSE]
        for h in heads:
            if h in sent_of:
                add_e += [(node[h], sent_of[h]), (sent_of[h], node[h])]; add_t += [n_relations + 18, n_relations + 19]; add_f += [CLAUSE, CLAUSE]
            if h in head and owner.get(head[h], h) != h:                                   # subordinate -> governing clause
                g = node[owner[head[h]]]
                add_e += [(node[h], g), (g, node[h])]; add_t += [n_relations + 20, n_relations + 21]; add_f += [CLAUSE, CLAUSE]
            ctype = "main" if h not in head else ("conj" if label[h] == "conj" else label[h])
            if ctype not in CLAUSE_TYPES:            # cycle root in a scrambled tree (never on real parses): treat as main
                ctype = "main"
            clauses["ctype"].append(CLAUSE_TYPES.index(ctype) + 1)
            clauses["position"].append(h / max(n_tok - 1, 1))
            clauses["size"].append(np.log1p(size[h]))
        clauses["count"] = len(heads)
    if add_e:
        return np.array(add_e, np.int64).T, np.array(add_t, np.int64), np.array(add_f, np.int64), clauses
    return np.zeros((2, 0), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), clauses


def prepare_record(rec, *, edges, words, chars, edge_labels, scramble=False, n_relations=95, ft_index=None, syntax=(), token_sentence=False):
    """Compact lexical record -> tensors for the v2 model (edge families selected, sentence edges added)."""
    if scramble:
        rec = scramble_dependency(rec, edge_labels)
    fam = rec["edge_family"]
    keep = np.isin(fam, [FAMILY[e] for e in edges if e not in ("sent", "skip", "disc", "clause", "rep")])
    ei, et, ef = rec["edge_index"][:, keep], rec["edge_type"][keep].astype(np.int64), fam[keep].astype(np.int64)
    if "sent" in edges:
        sent_nodes = np.flatnonzero(rec["x"][:, 7].astype(np.float32) > 0)
        if len(sent_nodes) > 1:
            a, b = sent_nodes[:-1], sent_nodes[1:]
            ei = np.concatenate([ei, np.stack([a, b]), np.stack([b, a])], 1)
            et = np.concatenate([et, np.full(len(a), n_relations), np.full(len(a), n_relations + 1)])
            ef = np.concatenate([ef, np.full(2 * len(a), SENT)])
    if "skip" in edges:                                   # ordered transitions 2 and 3 tokens apart, within a sentence
        nxt = {}
        for i in np.flatnonzero(fam == SEQ):
            if edge_labels[int(rec["edge_type"][i])] == "next":
                nxt[int(rec["edge_index"][0, i])] = int(rec["edge_index"][1, i])
        add_e, add_t = [], []
        for a in nxt:
            b = nxt[a]
            for d, rid in ((2, n_relations + 2), (3, n_relations + 3)):
                b = nxt.get(b) if b is not None else None
                if b is None:
                    break
                add_e += [(a, b), (b, a)]; add_t += [rid, rid + 2]
        if add_e:
            ei = np.concatenate([ei, np.array(add_e).T], 1)
            et = np.concatenate([et, np.array(add_t)])
            ef = np.concatenate([ef, np.full(len(add_e), SKIP)])
    if "rep" in edges:                                    # each word token <-> its previous occurrence in the post (case-folded)
        rep_e, rep_t, last = [], [], {}
        for i, t in enumerate(rec["tokens"]):
            if rec["x"][i, 6] > 0:                        # punctuation repeats are trivial
                continue
            key = t.lower()
            if key in last:
                base = n_relations + (22 if rec["x"][i, 5] > 0 else 24)      # function word vs. content word
                rep_e += [(last[key], i), (i, last[key])]; rep_t += [base, base + 1]
            last[key] = i
        if rep_e:
            ei = np.concatenate([ei, np.array(rep_e, np.int64).T], 1)
            et = np.concatenate([et, np.array(rep_t, np.int64)])
            ef = np.concatenate([ef, np.full(len(rep_e), REP)])
    n = rec["x"].shape[0]
    tokens = rec["tokens"]
    word = np.zeros(n, np.int32)
    char = np.zeros((n, CHAR_PER_TOKEN), np.int16)
    ftid = np.zeros(n, np.int32)                          # row 0 of the frozen fastText table = non-token node
    for i, t in enumerate(tokens):
        word[i] = words.get(t.lower(), 1)
        char[i] = chars(t)
        if ft_index is not None:
            ftid[i] = ft_index[t]
    extra = syntax_annotations(rec, edge_labels, ei, ef, syntax) if syntax else {}
    x, node_id = rec["x"].astype(np.float32), rec["node_id"].astype(np.int64)
    if {"disc", "clause"} & set(edges):
        oe, ot, of, cl = organisation_structure(rec, edge_labels, edges, n_relations)
        ei, et, ef = np.concatenate([ei, oe], 1), np.concatenate([et, ot]), np.concatenate([ef, of])
        for k in ("arc_bin", "sn"):                                   # arc annotations are 0 on the new edges
            if k in extra:
                extra[k] = np.concatenate([extra[k], np.zeros(oe.shape[1], np.int64)])
        if "clause" in edges:
            m = cl["count"]
            cx = np.zeros((m, x.shape[1]), np.float32)
            cx[:, 2], cx[:, 3] = cl["position"], cl["size"]          # same convention as sentence nodes
            x, node_id = np.concatenate([x, cx]), np.concatenate([node_id, np.zeros(m, np.int64)])
            word, char, ftid = np.concatenate([word, np.zeros(m, np.int32)]), np.concatenate([char, np.zeros((m, CHAR_PER_TOKEN), np.int16)]), \
                np.concatenate([ftid, np.zeros(m, np.int32)])
            extra["ctype"] = np.concatenate([np.zeros(n, np.int64), np.array(cl["ctype"], np.int64)])
            extra["is_clause"] = extra["ctype"] > 0
            if "tree" in extra:
                extra["tree"] = np.concatenate([extra["tree"], np.zeros((m, extra["tree"].shape[1]), np.float32)])
    if token_sentence:                                    # sentence ordinal of every token node (-1 elsewhere); tokens/sentences are in order
        sent_nodes = np.flatnonzero(rec["x"][:, 7].astype(np.float32) > 0)
        members, tok_sent = _sentence_members(rec, edge_labels), np.full(x.shape[0], -1, np.int64)
        for k, sn in enumerate(sent_nodes):
            tok_sent[members.get(int(sn), [])] = k
        extra["tok_sent"] = tok_sent
    extra = {k: torch.from_numpy(v) for k, v in extra.items()}
    return Data(ftid=torch.from_numpy(ftid), x=torch.from_numpy(x), node_id=torch.from_numpy(node_id),
                word=torch.from_numpy(word), char=torch.from_numpy(char), edge_index=torch.from_numpy(ei.astype(np.int64)),
                edge_type=torch.from_numpy(et), edge_family=torch.from_numpy(ef), edge_attr=torch.ones(ei.shape[1], 3), **extra)


def collate(datas, device):
    return Batch.from_data_list(datas).to(device)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _mean(values, target, n):
    total = values.new_zeros((n, values.shape[-1])).index_add_(0, target, values)
    count = values.new_zeros(n).index_add_(0, target, values.new_ones(len(target)))
    return total / count.clamp_min(1)[:, None]


class EndpointLayerV2(nn.Module):
    """Token-token families (dep, seq): endpoint-conditioned gated messages; structural families (hier, sent):
    relation-gated. Each family averaged separately, mixed with learned per-channel weights."""
    def __init__(self, width, relations, families, rel_dim=16):
        super().__init__()
        self.families = [FAMILY[f] for f in families]
        self.rel = nn.Embedding(relations, rel_dim, padding_idx=0)
        self.pair = nn.ModuleDict({str(f): nn.ModuleDict({"inp": nn.Linear(2 * width + rel_dim, width), "msg": nn.Linear(width, width),
                                                          "gate": nn.Linear(width, 1)}) for f in self.families if f in (DEP, SEQ, SKIP, REP, ATTR, ENT)})
        self.struct = nn.ModuleDict({str(f): nn.ModuleDict({"lin": nn.Linear(width, width, bias=False), "gate": nn.Linear(rel_dim, width, bias=False)})
                                     for f in self.families if f in (HIER, SENT, DISC, CLAUSE)})
        self.self_linear = nn.Linear(width, width)
        self.mix = nn.Parameter(torch.ones(len(self.families), width))

    def forward(self, x, g, extra=None):
        src, dst = g.edge_index
        e = self.rel(g.edge_type)
        if extra is not None:                                                    # wave-8 arc annotations (0 rows off-arc)
            e = e + extra
        out = self.self_linear(x)
        for k, f in enumerate(self.families):
            sel = g.edge_family == f
            if not sel.any():
                continue
            if str(f) in self.pair:
                m = self.pair[str(f)]
                z = F.gelu(m["inp"](torch.cat((x[src[sel]], x[dst[sel]], e[sel]), -1)))
                msg = torch.sigmoid(m["gate"](z)) * m["msg"](z)
            else:
                m = self.struct[str(f)]
                msg = m["lin"](x[src[sel]]) * (1 + torch.tanh(m["gate"](e[sel])))
            out = out + self.mix[k] * _mean(msg, dst[sel], x.shape[0])
        return out


class AttentionLayerV2(nn.Module):
    """GATv2-style dynamic attention per family: score = a . LeakyReLU(W [h_src || h_dst || e_rel]),
    softmax over each node's incoming edges of that family (multi-head); value = W_v [h_src || e_rel].
    Families are attended separately and mixed with learned per-channel weights (as in EndpointLayerV2)."""
    def __init__(self, width, relations, families, rel_dim=16, heads=4):
        super().__init__()
        self.families, self.heads = [FAMILY[f] for f in families], heads
        self.rel = nn.Embedding(relations, rel_dim, padding_idx=0)
        self.score_in = nn.ModuleDict({str(f): nn.Linear(2 * width + rel_dim, width) for f in self.families})
        self.attn = nn.ParameterDict({str(f): nn.Parameter(torch.randn(heads, width // heads) * 0.1) for f in self.families})
        self.value = nn.ModuleDict({str(f): nn.Linear(width + rel_dim, width) for f in self.families})
        self.self_linear = nn.Linear(width, width)
        self.mix = nn.Parameter(torch.ones(len(self.families), width))

    def forward(self, x, g):
        from torch_geometric.utils import softmax
        src, dst = g.edge_index
        e = self.rel(g.edge_type)
        out = self.self_linear(x)
        width = x.shape[-1]
        for k, f in enumerate(self.families):
            sel = g.edge_family == f
            if not sel.any():
                continue
            h = F.leaky_relu(self.score_in[str(f)](torch.cat((x[src[sel]], x[dst[sel]], e[sel]), -1)), 0.2)
            score = (h.view(-1, self.heads, width // self.heads) * self.attn[str(f)]).sum(-1)          # (E, heads)
            alpha = softmax(score, dst[sel], num_nodes=x.shape[0])                                     # per destination
            v = self.value[str(f)](torch.cat((x[src[sel]], e[sel]), -1)).view(-1, self.heads, width // self.heads)
            msg = (alpha[..., None] * v).reshape(-1, width)
            out = out + self.mix[k] * x.new_zeros(x.shape).index_add_(0, dst[sel], msg)
        return out


class RelGateLayerV2(nn.Module):
    def __init__(self, width, relations):
        super().__init__()
        self.conv = RelationConv(width, width, relations)

    def forward(self, x, g):
        return self.conv(x, g)


class SequenceMixerLayer(nn.Module):
    """No-graph control layer with the graph's inputs, width and residual/FF blocks; only the mixing step differs.
    flat  : multi-head self-attention over all tokens of a post (document order via position embeddings);
            sentence/post nodes get a per-node linear map (as in the no-edges model).
    hier  : (1) self-attention among the tokens of each sentence; (2) self-attention among the sentences of a post,
            each sentence = its node + mean of its tokens; (3) top-down: the sentence state is added to its tokens;
            post node <- mean of its sentence nodes.
    local : flat attention restricted to tokens within +-window positions (same receptive field per layer as seq edges).
    conv  : 1D convolution over the token sequence of a post (kernel 2*window+1; zero padding at post boundaries).
    nested: every node also keeps the per-node linear map of the no-edges model (h = self_linear(x) + mixing), so the
            no-edges model is a special case (mixing weights -> 0). local and conv are always nested."""
    def __init__(self, width, kind, heads=4, nested=False, window=1):
        super().__init__()
        self.kind, self.window = kind, window
        self.nested = nested or kind in ("local", "conv")
        if kind in ("flat", "local", "conv") or self.nested:             # hier (un-nested) overwrites every node
            self.self_linear = nn.Linear(width, width)
        if kind == "conv":
            self.conv = nn.Conv1d(width, width, 2 * window + 1, padding=window)
        else:
            self.tok_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        if kind == "hier":
            self.sent_attn = nn.MultiheadAttention(width, heads, batch_first=True)
            self.down = nn.Linear(width, width)
            self.up = nn.Linear(width, width)

    def _attend(self, attn, values, group, window=None):
        """Self-attention within each group (group ids are sorted, contiguous); optional +-window band mask."""
        from torch_geometric.utils import to_dense_batch
        dense, mask = to_dense_batch(values, group)
        band = None
        if window is not None:
            pos = torch.arange(dense.shape[1], device=values.device)
            band = (pos[None, :] - pos[:, None]).abs() > window                 # True = not allowed to attend
        out, _ = attn(dense, dense, dense, key_padding_mask=~mask, attn_mask=band, need_weights=False)
        return out[mask]

    def _convolve(self, values, group):
        from torch_geometric.utils import to_dense_batch
        dense, mask = to_dense_batch(values, group)                             # padding rows are zeros
        return self.conv(dense.transpose(1, 2)).transpose(1, 2)[mask]

    def forward(self, x, g, idx):
        tok = idx["token"]
        if self.kind in ("flat", "local", "conv"):
            h = self.self_linear(x)
            if self.kind == "conv":
                mixed = self._convolve(x[tok], g.batch[tok])
            else:
                mixed = self._attend(self.tok_attn, x[tok], g.batch[tok], self.window if self.kind == "local" else None)
            return h.index_add(0, tok, mixed) if self.nested else h.index_copy(0, tok, mixed)
        sent = idx["sentence"]
        h = torch.zeros_like(x).index_copy(0, tok, self._attend(self.tok_attn, x[tok], idx["tok_group"]))
        s_in = x[sent] + _mean(x[tok], idx["tok_group"], len(sent))
        a_sent = self._attend(self.sent_attn, s_in, g.batch[sent])
        h = h.index_copy(0, sent, a_sent)
        h = h.index_add(0, tok, self.down(a_sent)[idx["tok_group"]])
        post = idx["post"]
        up = self.up(_mean(x[sent], g.batch[sent], g.num_graphs))
        h = h.index_copy(0, post, up[g.batch[post]])
        return h + self.self_linear(x) if self.nested else h


class RelationalStyleEncoderV2(nn.Module):
    def __init__(self, node_vocab, relations, forward_relation, *, word_vocab, lexical="none", edges=("dep", "hier"),
                 message="endpoint", readout="edge", layers=2, hidden=52, dim=128, rel_dim=16, lex_dim=24, ft_vectors=None, syntax=(),
                 mixer="graph", pos_init="normal", node_extra=0, longtext_relations=0, register_readout=False):
        """node_extra / longtext_relations / register_readout: PAN long-text options (longtext.py); the defaults
        reproduce the pre-P2b model exactly (same parameter shapes and computation)."""
        super().__init__()
        if mixer != "graph" and (edges or syntax):
            raise ValueError("sequence mixers are no-graph controls: use edges=() and no syntax annotations")
        self.mixer = mixer
        if pos_init not in POS_INITS:
            raise ValueError(f"pos_init must be one of {POS_INITS}")
        if pos_init == "none" and mixer != "graph" and MIXERS[mixer][0] not in ("conv", "local"):
            raise ValueError("pos_init 'none' is only meaningful for conv / local mixers (order is implicit in the window)")
        self.pos_init = pos_init
        self.lexical, self.readout, self.edges, self.syntax = lexical, readout, tuple(edges), tuple(syntax)
        if {"arcgeo", "sngram"} & set(self.syntax) and message != "endpoint":
            raise ValueError("arc annotations are implemented for endpoint messages only")
        if "arcgeo" in self.syntax:
            self.arc_embedding = nn.Embedding(2 * len(ARC_BINS) + 3, rel_dim, padding_idx=0)
        if "sngram" in self.syntax:
            self.sn_embedding = nn.Embedding(SN_BUCKETS + 1, rel_dim, padding_idx=0)
        self.node_embedding = nn.Embedding(node_vocab, 16, padding_idx=0)
        extra = 0
        if "word" in lexical:
            self.word_embedding = nn.Embedding(word_vocab, lex_dim, padding_idx=0); extra += lex_dim
        if "char" in lexical:
            self.char_embedding = nn.Embedding(CHAR_BUCKETS, lex_dim, padding_idx=0); extra += lex_dim
        if "ft" in lexical.split("+"):                    # frozen pretrained fastText vectors (not a parameter)
            if ft_vectors is None:
                raise ValueError("lexical 'ft' needs ft_vectors")
            self.register_buffer("ft_vectors", ft_vectors.float(), persistent=False); extra += ft_vectors.shape[1]
        extra += TREE_FEATURES if "tree" in self.syntax else 0
        self.node_extra, self.register_readout = node_extra, register_readout
        self.input = nn.Linear(len(FEATURE_NAMES) + 16 + extra + node_extra, hidden)   # node_extra: g.nf columns (e.g. dialogue flag)
        n_rel = relations + EXTRA_RELATIONS + longtext_relations                 # + sentence next/previous, skip +2/+3, long-text block
        make = {"endpoint": lambda: EndpointLayerV2(hidden, n_rel, edges), "attention": lambda: AttentionLayerV2(hidden, n_rel, edges),
                "relgate": lambda: RelGateLayerV2(hidden, n_rel)}[message]
        if mixer != "graph":
            kind, nested = MIXERS[mixer]
            self.layers = nn.ModuleList([SequenceMixerLayer(hidden, kind, nested=nested) for _ in range(layers)])
            if pos_init != "none":
                self.tok_position = nn.Embedding(MAX_TOKENS, hidden)           # flat: position in post; hier: position in sentence
                if kind == "hier":
                    self.sent_position = nn.Embedding(MAX_SENTENCES, hidden)
                if pos_init == "small":                                        # BERT/RoBERTa convention; nn.Embedding's N(0,1) default
                    for emb in (m for n, m in self.named_children() if n.endswith("_position")):   # swamps token states (waves 11-12)
                        nn.init.normal_(emb.weight, std=0.02)
        else:
            self.layers = nn.ModuleList([make() for _ in range(layers)]) if edges else nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.no_edges = not edges
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden)) for _ in range(layers)])
        self.ff_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.register_buffer("forward_relation", torch.tensor(list(forward_relation) + [False] * (EXTRA_RELATIONS + longtext_relations), dtype=torch.bool), persistent=False)
        width = ({"moments": 6, "edge": 8}[readout] + (2 if "clause" in self.edges else 0) + (3 if register_readout else 0)) * hidden
        if "clause" in self.edges:                                                # clause-type embedding on clause nodes
            self.clause_embedding = nn.Embedding(len(CLAUSE_TYPES) + 1, hidden, padding_idx=0)
        if readout == "edge":
            self.edge_rel = nn.Embedding(n_rel, rel_dim, padding_idx=0)
            self.edge_readout = nn.Sequential(nn.Linear(2 * hidden + rel_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.output = nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Linear(dim, dim))

    @staticmethod
    def _pool(values, batch, n):
        count = values.new_zeros(n).index_add_(0, batch, values.new_ones(len(batch))).clamp_min(1)[:, None]
        mean = values.new_zeros((n, values.shape[-1])).index_add_(0, batch, values) / count
        var = values.new_zeros((n, values.shape[-1])).index_add_(0, batch, (values - mean[batch]).pow(2)) / count
        return mean, (var + 1e-6).sqrt()

    @staticmethod
    def _max(values, batch, n):
        out = values.new_full((n, values.shape[-1]), -1e4).scatter_reduce(0, batch[:, None].expand_as(values), values, reduce="amax", include_self=True)
        return torch.where(out <= -1e4 + 1, torch.zeros_like(out), out)

    def _sequence_index(self, g, x):
        """Node index sets for the sequence mixers; adds position embeddings to x in place of order edges."""
        token = (g.x[:, 4:7].sum(1) > 0).nonzero().squeeze(1)              # token nodes come first in every post, in order
        sentence = (g.x[:, 7] > 0).nonzero().squeeze(1)
        is_other = torch.ones(len(x), dtype=torch.bool, device=x.device); is_other[token] = False; is_other[sentence] = False
        idx = {"token": token, "sentence": sentence, "post": is_other.nonzero().squeeze(1)}
        local = token - g.ptr[g.batch[token]]                                # position of the token in its post
        if self.pos_init == "none":                                          # conv / local: order is implicit in the window
            return x, idx
        if MIXERS[self.mixer][0] != "hier":
            return x.index_add(0, token, self.tok_position(local.clamp_max(MAX_TOKENS - 1))), idx
        counts = torch.bincount(g.batch[sentence], minlength=g.num_graphs)
        offset = torch.cumsum(counts, 0) - counts
        group = offset[g.batch[token]] + g.tok_sent[token]                    # global sentence id of each token
        assert (g.tok_sent[token] >= 0).all(), "every token must belong to a sentence"
        first = torch.full((len(sentence),), len(x), device=x.device, dtype=torch.long).scatter_reduce(0, group, local, "amin")
        x = x.index_add(0, token, self.tok_position((local - first[group]).clamp_max(MAX_TOKENS - 1)))
        x = x.index_add(0, sentence, self.sent_position((torch.arange(len(sentence), device=x.device) - offset[g.batch[sentence]]).clamp_max(MAX_SENTENCES - 1)))
        idx["tok_group"] = group
        return x, idx

    def forward(self, g):
        parts = [g.x, self.node_embedding(g.node_id)]
        if "word" in self.lexical:
            parts.append(self.word_embedding(g.word.long()))
        if "ft" in self.lexical.split("+"):
            parts.append(self.ft_vectors[g.ftid.long()])
        if "char" in self.lexical:
            mask = (g.char > 0).float()
            parts.append((self.char_embedding(g.char.long()) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1))
        if "tree" in self.syntax:
            parts.append(g.tree)
        if self.node_extra:
            parts.append(g.nf)
        x = self.input(torch.cat(parts, -1))
        if "clause" in self.edges:
            x = x + self.clause_embedding(g.ctype)
        arc = None
        if "arcgeo" in self.syntax:
            arc = self.arc_embedding(g.arc_bin)
        if "sngram" in self.syntax:
            arc = self.sn_embedding(g.sn) if arc is None else arc + self.sn_embedding(g.sn)
        idx = None
        if self.mixer != "graph":
            x, idx = self._sequence_index(g, x)
        for layer, norm, ff, ff_norm in zip(self.layers, self.norms, self.ff, self.ff_norms):
            if idx is not None:
                h = layer(x, g, idx)
            else:
                h = layer(x) if self.no_edges else layer(x, g, arc) if arc is not None else layer(x, g)
            x = norm(x + F.gelu(h))
            x = ff_norm(x + ff(x))
        n = g.num_graphs
        token = g.x[:, 4:7].sum(1) > 0
        sentence = g.x[:, 7] > 0
        clause = g.is_clause if "clause" in self.edges else torch.zeros_like(token)
        post = ~(token | sentence | clause)
        t_mean, t_std = self._pool(x[token], g.batch[token], n)
        s_mean, s_std = self._pool(x[sentence], g.batch[sentence], n)
        p_mean, _ = self._pool(x[post], g.batch[post], n)
        if self.register_readout:                    # token pools split by register: narration and dialogue pooled separately
            out = []
            for m in (token & ~g.dlg, token & g.dlg):
                out += [*self._pool(x[m], g.batch[m], n), self._max(x[m], g.batch[m], n)]
            out += [s_mean, s_std, p_mean]
        else:
            out = [t_mean, t_std, self._max(x[token], g.batch[token], n), s_mean, s_std, p_mean]
        if "clause" in self.edges:
            out += list(self._pool(x[clause], g.batch[clause], n))
        if self.readout == "edge":
            src, dst = g.edge_index
            fwd = (g.edge_family == DEP) & self.forward_relation[g.edge_type]
            if fwd.any():
                e = self.edge_rel(g.edge_type[fwd]) + (arc[fwd] if arc is not None else 0)
                q = self.edge_readout(torch.cat((x[src[fwd]], x[dst[fwd]], e), -1))
                e_mean, e_std = self._pool(q, g.batch[src[fwd]], n)
            else:                                                                # no dependency family: empty edge pool
                e_mean = e_std = x.new_zeros((n, x.shape[-1]))
            out += [e_mean, e_std]
        return self.output(torch.cat(out, -1))
