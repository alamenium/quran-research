"""Contrastive projection head on frozen FastConformer logprob features.

Goal: make the per-verse embedding reciter-invariant (so an unseen reciter's
recitation lands near the reference verse) and separate subset-confusable verses.

- Features: precomputed `probmean_noblank` (1024-d) embeddings per verse for
  Alafasy (index/ref_embeddings.npz) + Husary (index/emb_husary.npz).
- Positives: same verse, different reciter.
- Negatives: in-batch (CLIP-style symmetric InfoNCE). Batches are ENRICHED with
  each anchor's subset-related verses (subset_map.json) so the hard negatives the
  subset problem cares about are contrasted explicitly.
- Head: 1024 -> 512 -> 256, GELU, L2-normalized. Frozen encoder; only the head trains.

After training: re-embed all verses through the head -> FAISS index -> re-validate
on the 53-sample benchmark and print before/after.

Run AFTER precompute_reciter.py --reciter husary has finished.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

IDX = HERE / "index"
POOLING = "probmean_noblank"
DIM_IN = 1024
DIM_OUT = 256
EPOCHS = 200
BATCH_VERSES = 256
TEMP = 0.05
LR = 1e-3
SEED = 0


class Head(nn.Module):
    def __init__(self, d_in=DIM_IN, d_out=DIM_OUT):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def load_features():
    al = np.load(IDX / "ref_embeddings.npz")
    hu = np.load(IDX / "emb_husary.npz")
    A = al[f"emb_{POOLING}"].astype(np.float32)
    H = hu[f"emb_{POOLING}"].astype(np.float32)
    a_done, h_done = al["done"], hu["done"]
    both = np.where(a_done & h_done)[0]   # verses usable as positive pairs
    a_only = np.where(a_done)[0]          # all indexable verses
    return A, H, both, a_only


def build_hard_neg_map():
    sm = json.load(open(HERE / "subset_map.json"))
    hn = {}
    for i_str, js in sm["supersets"].items():
        hn.setdefault(int(i_str), set()).update(js)
        for j in js:
            hn.setdefault(j, set()).add(int(i_str))   # superset <-> subset both ways
    for i_str, js in sm["duplicates"].items():
        hn.setdefault(int(i_str), set()).update(js)
    return {k: list(v) for k, v in hn.items()}


def make_batches(verse_ids, hard_neg, rng, target=BATCH_VERSES, max_hn=2):
    ids = list(verse_ids)
    rng.shuffle(ids)
    batches, cur = [], []
    seen = set()
    for v in ids:
        if v in seen:
            continue
        cur.append(v); seen.add(v)
        for hnv in hard_neg.get(v, [])[:max_hn]:
            if hnv not in seen and hnv in verse_set:
                cur.append(hnv); seen.add(hnv)
        if len(cur) >= target:
            batches.append(cur); cur, seen = [], set()
    if len(cur) > 2:
        batches.append(cur)
    return batches


def info_nce(a, h, temp):
    logits = a @ h.t() / temp                       # [B,B]
    labels = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def train():
    global verse_set
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    A, H, both, a_only = load_features()
    verse_set = set(both.tolist())
    hard_neg = build_hard_neg_map()
    print(f"[train] pairs(both reciters)={len(both)}  indexable={len(a_only)}  device={device}", flush=True)

    At = torch.tensor(A, device=device)
    Ht = torch.tensor(H, device=device)
    head = Head().to(device)
    opt = torch.optim.Adam(head.parameters(), lr=LR)

    for ep in range(EPOCHS):
        head.train()
        batches = make_batches(both, hard_neg, rng)
        tot = 0.0
        for bv in batches:
            idx = torch.tensor(bv, device=device)
            a = head(At[idx]); h = head(Ht[idx])
            loss = info_nce(a, h, TEMP)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if ep % 20 == 0 or ep == EPOCHS - 1:
            print(f"[train] epoch {ep:3d} loss={tot/max(1,len(batches)):.4f}", flush=True)

    torch.save(head.state_dict(), IDX / "head.pt")

    # Re-embed every indexable verse through the head: head(mean of reciter views).
    head.eval()
    with torch.no_grad():
        vecs = []
        for r in a_only:
            views = [A[r]]
            if H[r].any():
                views.append(H[r])
            m = np.mean(views, axis=0)
            m = m / (np.linalg.norm(m) + 1e-9)
            vecs.append(m)
        ref = torch.tensor(np.stack(vecs), device=device)
        proj = head(ref).cpu().numpy().astype(np.float32)

    meta = [{"row": int(r),
             "surah": int(QDB.verses[r]["surah"]),
             "ayah": int(QDB.verses[r]["ayah"])} for r in a_only]

    # Embed the 53 test samples THROUGH encoder THEN head (before importing faiss).
    import encoder
    samples = json.load(open(PROJECT_ROOT / "benchmark" / "test_corpus" / "manifest.json"))["samples"]
    q_proj = []
    with torch.no_grad():
        for s in samples:
            e = encoder.embed(str(PROJECT_ROOT / "benchmark" / "test_corpus" / s["file"]), POOLING)
            q = head(torch.tensor(e, device=device).unsqueeze(0)).cpu().numpy().astype(np.float32)
            q_proj.append(q)

    # Now faiss (torch already loaded+used).
    import faiss
    faiss.omp_set_num_threads(1)
    index = faiss.IndexFlatIP(DIM_OUT)
    index.add(np.ascontiguousarray(proj))
    faiss.write_index(index, str(IDX / "faiss_trained.index"))
    json.dump(meta, open(IDX / "verse_metadata_trained.json", "w"), ensure_ascii=False)

    # Score with runner parity.
    from benchmark.runner import score_sequence, _predict_to_emissions
    tot_r = tot_p = tot_s = top1 = topk = 0.0
    from collections import defaultdict
    by_src = defaultdict(lambda: [0.0, 0, 0, 0]); by_cat = defaultdict(lambda: [0.0, 0])
    for s, q in zip(samples, q_proj):
        exp = s.get("expected_verses", [{"surah": s["surah"], "ayah": s["ayah"]}])
        D, I = index.search(q, 5)
        cands = [meta[i] for i in I[0] if i != -1]
        top = cands[0]
        res = {"surah": top["surah"], "ayah": top["ayah"], "ayah_end": None, "score": float(D[0][0])}
        sc = score_sequence(exp, _predict_to_emissions(res))
        for alt in s.get("also_accept", []):
            a2 = score_sequence(alt, _predict_to_emissions(res))
            if a2["sequence_accuracy"] > sc["sequence_accuracy"]:
                sc = a2
        es = {(e["surah"], e["ayah"]) for e in exp}
        t1 = (top["surah"], top["ayah"]) in es
        tk = any((c["surah"], c["ayah"]) in es for c in cands)
        tot_r += sc["recall"]; tot_p += sc["precision"]; tot_s += sc["sequence_accuracy"]
        top1 += t1; topk += tk
        src = by_src[s.get("source", "?")]; src[0] += sc["recall"]; src[1] += 1; src[2] += t1; src[3] += tk
        c = by_cat[s["category"]]; c[0] += sc["recall"]; c[1] += 1
    n = len(samples)
    print("\n==== TRAINED HEAD — validation ====")
    print(f"recall={tot_r/n:.1%}  precision={tot_p/n:.1%}  seqAcc={tot_s/n:.1%} "
          f"top1={top1/n:.1%}  top5={topk/n:.1%}")
    print("by source:", {k: f"r{v[0]/v[1]:.0%}/t1{v[2]/v[1]:.0%}/t5{v[3]/v[1]:.0%}(n{v[1]})"
                         for k, v in sorted(by_src.items())})
    print("by category:", {k: f"{v[0]/v[1]:.0%}(n{v[1]})" for k, v in sorted(by_cat.items())})
    json.dump({"recall": tot_r/n, "top1": top1/n, "top5": topk/n},
              open(IDX / "validation_trained.json", "w"))


if __name__ == "__main__":
    from shared.quran_db import QuranDB
    QDB = QuranDB()
    train()
