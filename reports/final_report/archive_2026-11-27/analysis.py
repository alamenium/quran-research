# %% [markdown]
# # True Verse / c2c-direct
# ENG-500 Data Science for Engineers | Youssef Elkhayat
#
# Run top to bottom from this directory or the repository root. The first run
# can fetch missing public EveryAyah clips into the ignored local cache.
# Subsequent runs use that cache. No private recording is transmitted.
# The closed-set classification experiment and archived retrieval results
# use different tasks and must be interpreted separately.

# %%
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "benchmark/test_corpus_neana/manifest.json").is_file())
OUT = ROOT / "reports/final_report"
CACHE = ROOT / "compare/corpus_report_audio"
SEED = 42
SR = 16_000
RECITERS = {
    "alafasy": ("Alafasy_128kbps", "train"),
    "husary": ("Husary_128kbps", "train"),
    "sudais": ("Abdurrahmaan_As-Sudais_64kbps", "train"),
    "minshawy": ("Minshawy_Murattal_128kbps", "validation"),
    "abdul_basit": ("Abdul_Basit_Murattal_64kbps", "test"),
    "neana": ("Ahmed_Neana_128kbps", "test"),
}
PALETTE = ["#2c6f74", "#ba6247", "#61839e"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})

# %% [markdown]
# ## Phase I. Acquisition and label integrity
# Sample 12 distinct references from each upstream Neana manifest category.
# Use the same references for every reciter. Labels identify the verse; the
# filenames and reciter identities do not enter the feature matrix. Audit
# exact duplicates across all splits before fitting any model.

# %%
quran = pd.read_json(ROOT / "data/quran.json")
required = ["surah", "ayah", "text_clean", "text_uthmani"]
assert not quran[required].isna().any().any()
assert not quran.duplicated(["surah", "ayah"]).any()
assert len(quran) == 6236 and quran.surah.nunique() == 114
quran["words"] = quran.text_clean.str.split().str.len()
verse_text = quran.set_index(["surah", "ayah"])
source = ROOT / "benchmark/test_corpus_neana"
manifest = json.loads((source / "manifest.json").read_text())["samples"]
categories = ("short", "medium", "long")
rng = np.random.default_rng(SEED)
chosen = []
for category in categories:
    pool = sorted((s for s in manifest if s["category"] == category),
                  key=lambda s: s["file"])
    chosen.extend(pool[i] for i in rng.choice(len(pool), 12, replace=False))
assert len({s["file"] for s in chosen}) == 36


def get_audio(reciter, folder, filename):
    if reciter == "neana":
        return source / filename
    local = ROOT / "data/reciters" / reciter / filename
    cached = CACHE / reciter / filename
    if cached.is_file():
        return cached
    # The bulk downloader writes directly to the destination. Reuse a full
    # local reciter directory or use the report's separate atomic cache.
    if reciter == "alafasy" and local.is_file() and local.stat().st_size:
        return local
    cached.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://everyayah.com/data/{folder}/{filename}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                if not response.headers.get_content_type().startswith("audio/"):
                    raise ValueError(f"Unexpected content type at {url}")
                raw = response.read()
            if not raw:
                raise ValueError(f"Empty response at {url}")
            tmp = cached.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(cached)
            return cached
        except (OSError, ValueError):
            if attempt == 2:
                raise


def read_record(item):
    reciter, (folder, split), sample = item
    s, a = sample["surah"], sample["ayah"]
    path = get_audio(reciter, folder, sample["file"])
    return {
        "ayah": f"{s}:{a}", "reciter": reciter, "split": split,
        "category": sample["category"], "words": int(verse_text.loc[(s, a), "words"]),
        "path": path, "sha256": sha256(path.read_bytes()).hexdigest(),
    }


tasks = [(reciter, spec, sample) for reciter, spec in RECITERS.items() for sample in chosen]
with ThreadPoolExecutor(max_workers=6) as pool:
    records = pd.DataFrame(pool.map(read_record, tasks))
assert not records.duplicated(["reciter", "ayah"]).any()
assert not records.sha256.duplicated().any(), "Exact audio duplicate across records"
assert records.groupby("reciter").size().eq(36).all()
print(records.groupby(["split", "reciter"]).size().to_string())

# %% [markdown]
# ## Phase II. Cleaning and feature engineering
# Decode mono float32 at 16 kHz and reject missing, invalid or silent inputs.
# Summarize 20 MFCCs by mean and standard deviation across the whole clip
# and across three equal frame blocks. Retain a separate log-duration
# feature. RMS and word count are descriptive only.

# %%
def feature_record(path):
    samples, _ = librosa.load(path, sr=SR, mono=True, dtype=np.float32)
    if len(samples) < 1024 or not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError(f"Invalid or silent recording: {path}")
    duration = len(samples) / SR
    rms = float(np.sqrt(np.mean(samples ** 2)))
    mfcc = librosa.feature.mfcc(y=samples, sr=SR, n_mfcc=20, n_fft=512,
                                hop_length=160, n_mels=40)
    if mfcc.shape[1] < 3 or not np.isfinite(mfcc).all():
        raise ValueError(f"Invalid feature matrix for {path}")
    groups = [mfcc, *np.array_split(mfcc, 3, axis=1)]
    features = [v for g in groups for v in (g.mean(axis=1), g.std(axis=1))]
    return duration, rms, np.r_[np.concatenate(features), np.log1p(duration)]


decoded = [feature_record(path) for path in records.path]
records["duration_s"], records["rms"], features = zip(*decoded)
X, y = np.stack(features), records.ayah.to_numpy()
print(f"Decoded {len(X)} clips. Feature matrix: {X.shape}")

# %% [markdown]
# ## Phase III. Exploratory analysis
# Inspect duration and amplitude distributions and the association between
# canonical word count and duration. Category tags come from the Neana
# manifest, so they are fixed across renditions of each verse.

# %%
fig, axes = plt.subplots(2, 2, figsize=(9, 5.9), layout="constrained")
axes[0, 0].hist(records.duration_s, bins=20, color=PALETTE[0], edgecolor="white")
axes[0, 0].set(xlabel="Duration (s)", ylabel="Clips", title="A. Clip duration")
axes[0, 1].boxplot([records.loc[records.category == c, "duration_s"] for c in categories],
                   tick_labels=categories, showmeans=True)
axes[0, 1].set(ylabel="Duration (s)", title="B. Duration by source category")
for category, color in zip(categories, PALETTE):
    block = records[records.category == category]
    axes[1, 0].scatter(block.words, block.duration_s, label=category, s=16,
                       color=color, alpha=0.52, edgecolors="none")
axes[1, 0].set(xlabel="Words in reference verse", ylabel="Duration (s)",
               title="C. Verse length and clip duration")
axes[1, 0].legend(frameon=False, fontsize=8)
axes[1, 1].hist(records.rms, bins=18, color=PALETTE[2], edgecolor="white")
axes[1, 1].set(xlabel="RMS amplitude", ylabel="Clips", title="D. Recording level")
fig.savefig(OUT / "eda.pdf")
plt.show()

summary = records.groupby("category").duration_s.agg(
    ["count", "min", "median", "max"]).round(3)
print(summary.to_string())
# Correlation across verse-level medians avoids counting six renditions as
# independent reference word counts. This statistic is descriptive.
by_verse = records.groupby("ayah").agg(words=("words", "first"),
                                      duration=("duration_s", "median"))
rho = float(by_verse.corr(method="spearman").iloc[0, 1])
print(f"Spearman rho across verse medians: {rho:.3f}")

# %% [markdown]
# ## Phase IV. Train and tune three classifiers
# For each model, fit every parameter setting on three training reciters
# and compare macro-F1 on Minshawy. Refit the chosen setting on the four
# development reciters. Score the two reserved reciters only after tuning.
# StandardScaler is fitted inside the SVM and kNN pipelines.

# %%
dev = records.split.ne("test").to_numpy()
test = ~dev
split = PredefinedSplit(np.where(records.loc[dev, "split"] == "validation", 0, -1))
models = {
    "k-nearest neighbors": (
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7],
         "kneighborsclassifier__weights": ["uniform", "distance"]},
    ),
    "RBF SVM": (
        make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]},
    ),
    "Random forest": (
        RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
        {"max_depth": [5, 12, None], "max_features": ["sqrt", 0.5]},
    ),
}


def metrics(actual, pred):
    return {"accuracy": float(accuracy_score(actual, pred)),
            "macro_f1": float(f1_score(actual, pred, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(actual, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(actual, pred, average="macro", zero_division=0))}


results = {}
fitted = {}
for name, (model, grid) in models.items():
    search = GridSearchCV(model, grid, cv=split, scoring="f1_macro", error_score="raise")
    search.fit(X[dev], y[dev])
    fitted[name] = search.best_estimator_
    prediction = search.predict(X[test])
    test_reciters = records.loc[test, "reciter"].to_numpy()
    results[name] = {
        "params": search.best_params_, "validation_f1": float(search.best_score_),
        "grid_size": len(search.cv_results_["params"]),
        "test": metrics(y[test], prediction),
        "reciter_accuracy": {
            r: float(accuracy_score(y[test][test_reciters == r], prediction[test_reciters == r]))
            for r in sorted(set(test_reciters))
        },
    }
    print(name, results[name])
selected = max(results, key=lambda name: results[name]["validation_f1"])
print(f"Selected on validation: {selected}")

# %% [markdown]
# ## Phase V. Comparison and explanation
# Permute each feature block jointly over the held-out clips. A drop in
# macro-F1 measures sensitivity of the fitted model to this perturbation
# at this split. Neither the shuffle nor the resulting scores change the
# selected model. Report the full-Quran benchmark on its original scale.

# %%
groups = {"Global MFCC": slice(0, 40), "Early MFCC": slice(40, 80),
          "Middle MFCC": slice(80, 120), "Late MFCC": slice(120, 160),
          "Log duration": slice(160, 161)}
xt, yt = X[test], y[test]
model = fitted[selected]
unshuffled = results[selected]["test"]["macro_f1"]
rng = np.random.default_rng(SEED)
importance = {}
for name, cols in groups.items():
    drops = []
    for _ in range(40):
        shuffled = xt.copy()
        shuffled[:, cols] = xt[rng.permutation(len(xt)), cols]
        score = f1_score(yt, model.predict(shuffled), average="macro", zero_division=0)
        drops.append(unshuffled - score)
    importance[name] = {"mean": float(np.mean(drops)), "sd": float(np.std(drops, ddof=1))}

fig, axes = plt.subplots(1, 2, figsize=(9, 3.05), layout="constrained")
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.18)
labels = list(results)
axes[0].barh(labels, [100 * results[n]["test"]["macro_f1"] for n in labels],
             color=PALETTE, height=0.55)
axes[0].invert_yaxis()
axes[0].set(xlim=(0, 100), xlabel="Held-out macro-F1 (%)", title="A. Classifier comparison")
axes[1].barh(list(importance), [100 * v["mean"] for v in importance.values()],
             xerr=[100 * v["sd"] for v in importance.values()], color=PALETTE[0],
             capsize=3, height=0.55)
axes[1].axvline(0, color="#202020", lw=0.7)
axes[1].invert_yaxis()
axes[1].set(xlabel="Macro-F1 drop (percentage points)", title="B. Block permutation")
fig.savefig(OUT / "models.pdf")
plt.show()
print(pd.DataFrame(importance).T.round(3).to_string())

# %%
retrieval = {}
for corpus in ("v1", "mixed100", "personal193"):
    raw = json.loads((ROOT / "compare" / f"results_{corpus}_seed0.json").read_text())
    retrieval[corpus] = {k: raw[k] for k in ("n", "results", "head_to_head")}
    assert all(m["n"] == raw["n"] for m in raw["results"].values())
    print(corpus, {name: round(100 * row["seq"], 2) for name, row in raw["results"].items()})

fig, ax = plt.subplots(figsize=(7.5, 2.8), layout="constrained")
centers = np.arange(len(retrieval))
for i, (prefix, name) in enumerate([("YAZIN", "Upstream baseline"), ("OURS", "c2c-direct")]):
    values = [100 * next(v["seq"] for k, v in s["results"].items() if k.startswith(prefix))
              for s in retrieval.values()]
    bars = ax.barh(centers + (i - 0.5) * 0.27, values, height=0.26,
                   color=PALETTE[i], label=name)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
ax.set(yticks=centers, yticklabels=["v1 (53)", "Mixed (100)", "Personal (193)"],
       xlim=(0, 108), xlabel="Exact ordered sequence accuracy (%)")
ax.set_xticks(np.arange(0, 101, 20))
ax.invert_yaxis()
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
fig.savefig(OUT / "retrieval.pdf")
plt.show()

# %%
payload = {
    "seed": SEED, "n": len(X), "text_rows": len(quran),
    "surahs": int(quran.surah.nunique()),
    "duplicated_normalized_rows": int(quran.text_clean.duplicated(keep=False).sum()),
    "duration": {"min": float(records.duration_s.min()),
                 "median": float(records.duration_s.median()),
                 "max": float(records.duration_s.max())},
    "rms": {"min": float(records.rms.min()), "max": float(records.rms.max())},
    "duration_by_category": summary.to_dict(orient="index"),
    "spearman_verse_medians": rho,
    "selected": selected, "models": results, "permutation": importance,
    "retrieval": retrieval,
}
(OUT / "analysis_results.json").write_text(json.dumps(payload, indent=2) + "\n")
records.drop(columns="path").to_csv(OUT / "audio_manifest.csv", index=False)
