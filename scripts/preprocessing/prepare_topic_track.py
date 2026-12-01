#!/usr/bin/env python
"""Phase B: freeze the topic-controlled evaluation track BEFORE any Phase B model is trained.

For every (repeat, query author) episode of the frozen development protocol, the topic advantage is
cosine(query, true author's 5-post profile) minus the mean cosine to the 99 negative profiles, using a
content-word TF-IDF model fitted on training-fit Blog texts only (function words removed). The track keeps
the 40% least-topical episodes (lowest advantage). The same episode set is used for every K and every model.

    python scripts/preprocessing/prepare_topic_track.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy.sparse as sp

from style_transfer_v1 import console
from style_transfer_v1.phase_a import load_matched, load_protocol, load_validation_graphs, save_json

OUT = ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1/protocol/topic_track.json"
FRACTION = 0.40


def main():
    console.banner("freeze topic-controlled track", output=console.rel(OUT), kept_fraction=FRACTION)
    if OUT.exists():
        console.summary(True, "already frozen; refusing to overwrite"); return
    from sklearn.feature_extraction.text import TfidfVectorizer
    protocol, val, matched = load_protocol(), load_validation_graphs(), load_matched()
    function = {l.split(":", 1)[1] for l in val["vocabulary"]["node_labels"] if l.startswith("FUNC:")}

    def tokenize(t):
        return [w for w in re.findall(r"[a-z][a-z']+", t.lower()) if w not in function and len(w) > 2 and w != "urllink"]

    console.section("1. Topic model (training-fit texts only)")
    tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, min_df=5, sublinear_tf=True, token_pattern=None)
    tfidf.fit([r["text"] for rs in matched["train"].values() for r in rs])
    console.kv({"vocabulary": len(tfidf.vocabulary_), "fit posts": sum(len(v) for v in matched["train"].values())})
    ids = sorted(val["texts"])
    m = tfidf.transform([val["texts"][p] for p in ids])
    vec = {p: m[i] for i, p in enumerate(ids)}

    console.section("2. Episode topic advantage")
    aindex = {a: i for i, a in enumerate(protocol["authors"])}
    advantage = {}
    for d in protocol["draws"]:
        sel = d["posts"]
        prof = sp.csr_matrix(np.vstack([np.asarray(sp.vstack([vec[r["post_id"]] for r in sel[a][1:6]]).mean(0)) for a in protocol["authors"]]))
        prof = sp.csr_matrix(prof.multiply(1 / np.maximum(np.sqrt(prof.multiply(prof).sum(1)), 1e-12)))
        for a in protocol["authors"]:
            sims = (prof[[aindex[b] for b in d["candidates"][a]]] @ vec[sel[a][0]["post_id"]].T).toarray().ravel()
            t = d["candidates"][a].index(a)
            advantage[f"{d['repeat']}:{a}"] = float(sims[t] - np.delete(sims, t).mean())
    threshold = float(np.quantile(list(advantage.values()), FRACTION))
    kept = sorted(k for k, v in advantage.items() if v <= threshold)
    console.kv({"episodes": len(advantage), "kept (least topical)": len(kept), "advantage threshold": round(threshold, 5),
                "authors represented": len({k.split(':', 1)[1] for k in kept})})

    save_json(OUT, {"schema": "phaseB_topic_track_v1", "protocol_sha256": protocol["protocol_sha256"], "kept_fraction": FRACTION,
                    "threshold": threshold, "episodes": kept, "advantage": advantage,
                    "definition": "least-topical 40% of (repeat, author) episodes by content-word TF-IDF topic advantage at K5; fitted on training-fit texts only",
                    "official_test_authors_used": 0})
    console.output(console.rel(OUT), "topic track")
    console.summary(True, f"{len(kept)} topic-controlled episodes frozen")


if __name__ == "__main__":
    main()
