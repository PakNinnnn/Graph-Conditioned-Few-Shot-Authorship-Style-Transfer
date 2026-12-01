"""Typed linguistic graph of one text: token, sentence and document nodes; sequential, dependency and hierarchical edges."""
from __future__ import annotations

import math
import re

import torch
from torch_geometric.data import Data

from style_graphs.extractors import _style_token

POS = tuple('ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split())


ORTHO = ('lower', 'upper', 'title', 'alpha', 'digit', 'has_digit', 'log_chars', 'repeat_chars', 'token_position', 'sentence_position')


MORPH = ('Tense=Past', 'Tense=Pres', 'Number=Sing', 'Number=Plur', 'Person=1', 'Person=2', 'Person=3', 'VerbForm=Fin')


FEATURE_NAMES = ('weight', 'log_count', 'position', 'log_token_count', 'is_pos', 'is_function', 'is_punct', 'is_sentence') + ORTHO + MORPH + POS


def rich_post(doc):
    tokens = [t for t in doc if not t.is_space]
    if not tokens or not doc.has_annotation('DEP') or not doc.has_annotation('SENT_START'):
        raise ValueError('rich graph requires nonempty text with dependency/sentence annotations; no silent dropping')
    sentences = list(doc.sents)
    positions = {t.i: i for i, t in enumerate(tokens)}
    sentence_id = {t.i: s for s, sent in enumerate(sentences) for t in sent}
    n, ns = len(tokens), len(sentences)
    x = torch.zeros((n + ns + 1, len(FEATURE_NAMES)))
    labels, edges, edge_labels, families = [], [], [], []
    def edge(a, b, label, family):
        edges.append((a, b)); edge_labels.append(label); families.append(family)
    for i, t in enumerate(tokens):
        identified = _style_token(t)
        label, kind = identified if identified else (f'POS:{t.pos_ or "X"}', 'pos')
        labels.append(label)
        s = sentence_id[t.i]
        x[i, :8] = torch.tensor([1 / n, math.log(2), i / max(1, n - 1), 0,
                                 kind == 'pos', kind == 'function_word', kind == 'punctuation', 0])
        text = t.text
        x[i, 8:18] = torch.tensor([text.islower(), text.isupper(), text.istitle(), text.isalpha(), text.isdigit(),
            any(c.isdigit() for c in text), math.log1p(len(text)), bool(re.search(r'(.)\1', text)),
            i / max(1, n - 1), s / max(1, ns - 1)])
        x[i, 18:26] = torch.tensor([v.split('=')[1] in t.morph.get(v.split('=')[0]) for v in MORPH])
        x[i, 26:] = torch.tensor([t.pos_ == p for p in POS])
        if t.head.i in positions and t.head.i != t.i:
            parent = positions[t.head.i]
            edge(parent, i, 'dep:' + (t.dep_ or 'unknown'), 2)
            edge(i, parent, 'rev:' + (t.dep_ or 'unknown'), 2)
        if i and sentence_id[tokens[i - 1].i] == s:
            edge(i - 1, i, 'next', 1); edge(i, i - 1, 'previous', 1)
        edge(i, n + s, 'token_to_sentence', 3); edge(n + s, i, 'sentence_to_token', 3)
    sizes = []
    for s, sentence in enumerate(sentences):
        size = sum(not t.is_space for t in sentence); sizes.append(size)
        labels.append('NODE:SENTENCE')
        x[n + s, 2], x[n + s, 3], x[n + s, 7] = s / max(1, ns - 1), math.log1p(size), 1
        edge(n + s, n + ns, 'sentence_to_post', 3); edge(n + ns, n + s, 'post_to_sentence', 3)
    labels.append('NODE:POST'); x[-1, 3] = math.log1p(n)
    target = torch.cat((x[:n, 8:16].mean(0), x[:n, 26:].mean(0), x[:n, 18:26].mean(0), torch.tensor([
        sum(t.text == 'i' for t in tokens) / n, sum(t.is_punct for t in tokens) / n,
        math.log1p(sum(sizes) / ns), math.log1p(float(torch.tensor(sizes, dtype=torch.float32).std(unbiased=False))),
        sum(t.lower_ in {"n't", "'re", "'ve", "'ll", "'m", "'d", "'s"} for t in tokens) / n])))
    graph = Data(x=x, edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
        edge_family=torch.tensor(families), edge_attr=torch.ones(len(edges), 3))
    return {'graph': graph, 'node_labels': labels, 'edge_labels': edge_labels, 'style': target}


def encode_rich_post(row, vocabulary):
    nodes = {v: i for i, v in enumerate(vocabulary.node_labels)}
    relations = {v: i for i, v in enumerate(vocabulary.edge_labels)}
    graph = row['graph'].clone()
    graph.node_id = torch.tensor([nodes.get(v, 0) for v in row['node_labels']])
    graph.edge_type = torch.tensor([relations.get(v, 0) for v in row['edge_labels']])
    return graph
