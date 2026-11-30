"""Write reports/final_report/trueverse_analysis.ipynb (the course notebook).

    ./.venv/bin/python research/build_notebook.py
    ./.venv/bin/python research/run_notebook.py reports/final_report/trueverse_analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# TrueVerse v3-passage: offline identification of recited Quran passages
ENG-500 Data Science for Engineers, final project notebook. Youssef Elkhayat.

The notebook follows the five course phases. Heavy steps (running the acoustic model on ~3,000 clips, decoding every configuration, the runtime benchmark) are scripts in `research/`; their outputs are saved in `research/results/`, and this notebook loads them. Set `RUN_HEAVY = True` to rerun those scripts first (several hours on a laptop). The verifier study in Phase IV is fast and runs here every time.

Run from `reports/final_report/` or the repository root with the project venv kernel."""),
code("""import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "research" / "common.py").exists())
sys.path.insert(0, str(ROOT / "research")); sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
RES = ROOT / "research" / "results"
FIG = ROOT / "reports" / "final_report"
RUN_HEAVY = False
pd.set_option("display.width", 140, "display.max_columns", 30)

def load(name):
    return json.load(open(RES / name))

def run(*args):
    print("$", " ".join(args)); subprocess.run([str(ROOT / ".venv/bin/python"), *args], check=True)

if RUN_HEAVY:
    for step in [["research/build_stress.py"],
                 ["research/cache_logprobs.py", "set_a", "set_b", "set_c", "neana", "personal193", "mixed100",
                  "stress_dev", "stress_test", "stress_train", "hard_train", "hard_test"],
                 ["research/check_reproduction.py"],
                 ["research/run_ablation.py", "--corpora", "stress_dev", "set_a", "--out", "dev_selection"],
                 ["research/run_ablation.py", "--corpora", "stress_test", "set_a", "set_b", "set_c", "neana",
                  "personal193", "mixed100", "--out", "ablation_test", "--configs", "v2_c2c", "S1_gate",
                  "S2_feas", "S3_textfix", "S4_ortho", "S5_passage", "S6_agree", "S8_cap", "v3_passage"],
                 ["research/stats.py"], ["research/diagnose.py", "v2_c2c"], ["research/diagnose.py", "v3_passage"],
                 ["research/run_ablation.py", "--configs", "v2_c2c", "v3_passage", "--corpora", "hard_test",
                  "--out", "ablation_hard"], ["research/stats.py", "ablation_hard"],
                 ["research/eda.py"], ["research/features.py"],
                 ["research/build_stress.py", "--dry-run"], ["research/data_stats.py"],
                 ["research/threshold_sweep.py"]]:
        run(*step)
print("project root:", ROOT)"""),

md("""## Phase I. Data acquisition
Labelled real recordings from the earlier phase (Sets A, B and C, Neana, RetaSy personal, mixed) and three corpora built from the 20-reciter EveryAyah archive. Five reciters, drawn with a fixed seed, are the only ones used for development; the other fifteen are test reciters."""),
code("""from common import load_corpus, dev_reciters, test_reciters, RECITERS_DIR
names = ["set_a", "set_b", "set_c", "neana", "personal193", "mixed100",
         "stress_dev", "stress_test", "stress_train", "hard_train", "hard_test"]
rows = []
for c in names:
    S = load_corpus(c)
    meta = json.load(open(ROOT / "research/cache/nemo" / c / "_meta.json"))
    dur = [meta[s["id"]]["duration_s"] for s in S]
    rows.append({"corpus": c, "clips": len(S), "speakers": len({s["speaker"] for s in S}),
                 "multi-verse": sum(len(s["expected"]) > 1 for s in S),
                 "median s": round(float(np.median(dur)), 1), "max s": round(float(np.max(dur)), 1)})
display(pd.DataFrame(rows).set_index("corpus"))
print("development reciters:", dev_reciters())
print("test reciters:", test_reciters())
files = {d.name: len(list(d.glob("*.mp3"))) for d in sorted(RECITERS_DIR.iterdir()) if d.is_dir()}
print(f"archive: {len(files)} reciters, {sum(files.values()):,} verse files")"""),
code("""# duplicate files across corpora (SHA-256 of each source file)
sha = {}
for c in names:
    meta = json.load(open(ROOT / "research/cache/nemo" / c / "_meta.json"))
    for sid, m in meta.items():
        sha.setdefault(m["sha256"], []).append(f"{c}/{sid}")
dups = {h: v for h, v in sha.items() if len(v) > 1}
by_pair = pd.Series(["+".join(sorted({x.split('/')[0] for x in v})) for v in dups.values()]).value_counts()
print(len(dups), "files appear in more than one place:"); display(by_pair.to_frame("files"))"""),

code("""# dataset statistics, rejected candidates and the label check (research/data_stats.py)
st = load("data_stats.json")
display(pd.DataFrame(st["groups"]).drop(columns=["corpora"]).round(2))
rej = st["rejections"]
print("verses excluded from every pool:", rej["_pools"])
display(pd.DataFrame({k: v for k, v in rej.items() if k != "_pools"}).fillna(0).astype(int))
print("Set C TLOG label check by match ratio:"); display(pd.DataFrame(st["label_check"]["bands"]))
print("recognizer error rates on whole-verse test clips:"); display(pd.DataFrame(st["error_rates"]).T.round(3))"""),

md("""## Phase II. Pre-processing and feature engineering
**Text.** The cleaned Quran text keeps four marks that are not spoken and are missing from the acoustic model's vocabulary. The model also writes standard Arabic spelling, often with vowel marks, while the cleaned text is normalised Uthmani spelling. `orthography.py` converts each verse to standard spelling, plain and vowelled."""),
code("""eda = load("eda.json")
t = eda["text"]
print("characters missing from the model vocabulary:", t["chars_missing_from_vocab"])
print(f"verses with an <unk> CTC target: {t['verses_with_unk_original']:,} of {t['verses']:,} "
      f"-> {t['verses_with_unk_fixed']} after removing the marks")
import decoder, orthography
d = decoder.db(True)
ex = [(1, 2), (2, 3), (2, 143), (38, 66), (55, 13), (2, 104)]
display(pd.DataFrame([{"verse": f"{s}:{a}", "cleaned Uthmani": d.get_verse(s, a)["text_clean"][:48],
                       "standard spelling": " ".join(orthography.verse_words(d.get_verse(s, a), False))[:48]}
                      for s, a in ex]).set_index("verse"))
idx = decoder.passage_index(True)
print(f"word index: {idx.n:,} words; plain and vowelled spellings aligned word for word:",
      len(idx.std[False]) == len(idx.std[True]) == idx.n)"""),
md("""**Audio and constructed clips.** Every file is decoded to 16 kHz mono float32 and hashed. Boundary, long-cut, fragment and truncated clips are cut at the quietest 100 ms inside a window of the verse's spoken part. The verifier's features are signals the decoder already has; missing values (the CTC margin when the text gate answers) are imputed with the training median plus an indicator, and linear models standardise features on training data only."""),
code("""st = load_corpus("stress_test")
man = json.load(open(ROOT / "research/corpora/stress_test/manifest.json"))["samples"]
frac = pd.DataFrame([m for m in man if m["category"] == "boundary"])[["spoken_frac_first", "spoken_frac_last"]]
print("boundary clips: share of each partial verse's recitation kept"); display(frac.describe().round(2).T)
F = pd.read_csv(RES / "verifier_features.csv")
from verifier import FEATURES
miss = F[FEATURES].isna().mean().sort_values(ascending=False)
print("missing-value rate by feature (non-zero only):"); display(miss[miss > 0].round(3).to_frame("missing"))"""),

md("""## Phase III. Exploratory data analysis
Three observations set the design: the CTC rescorer's loss was dominated by spelling, the model's spelling style varies by corpus, and most misses on the earlier benchmarks are verses whose words occur elsewhere."""),
code("""a = eda["audio"]
print(f"labelled-verse CTC loss per token: median {a['loss_old_median']:.2f} (old target) -> "
      f"{a['loss_new_median']:.3f} (model spelling); the model's own greedy output: {a['loss_own_median']:.4f}")
print(f"clips decoded with vowel marks: {100*a['vowelled_clips_frac']:.0f}%")
print(f"identical-text verses: {t['verses_in_identical_groups']} in {t['identical_groups']} groups "
      f"(largest {t['largest_identical_group']}); verses with a unique word bigram: {t['verses_with_unique_bigram']:,}")
print(f"fastest speech: {a['tokens_per_frame_max']:.2f} tokens/frame (old screen limit 0.5)")
run("research/make_figures.py")
display(Image(str(FIG / "png/fig_eda.png")))"""),
code("""# univariate and multivariate view of the verifier features (training data only)
import matplotlib.pyplot as plt
tr = F[F.corpus.isin(["stress_train", "hard_train"]) & (F.no_answer == 0)]
print("training clips:", len(tr), " errors:", int(tr.error.sum()))
display(tr.groupby("error")[["base_score", "chosen_loss_per_token", "transcript_vs_answer",
                             "conf_nonblank", "same_text_locations", "duration_s"]].median().round(3))
cols = ["base_score", "text_margin", "chosen_loss_per_token", "ctc_margin", "transcript_vs_answer",
        "len_ratio", "conf_nonblank", "entropy_mean", "blank_frac", "chars_per_sec", "duration_s"]
C = tr[cols + ["error"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(C)), C.columns, fontsize=8)
fig.colorbar(im, shrink=0.8, label="Spearman correlation"); ax.set_title("Verifier features (training data)")
plt.tight_layout(); plt.show()"""),

md("""## Phase IV. Modelling
**A. Identifier.** Each change is a switch in `research/decoder.py`. TrueVerse v2-c2c is the starting point and v3-passage the final configuration. Alternatives were chosen on stress-dev and Set A only; the test corpora were decoded once with the fixed ladder."""),
code("""dev, ab = load("dev_selection.json"), load("ablation_test.json")
def table(res, cfgs, cols):
    return pd.DataFrame({c: {k: round(100 * res["summary"][c]["by_corpus"][k]["seq"], 1) for k in cols}
                         for c in cfgs}).T
print("development (choice of alternatives):")
display(table(dev, list(dev["summary"]), ["stress_dev", "set_a"]))
print("test (decoded once):")
display(table(ab, list(ab["summary"]), ["stress_test", "set_a", "set_b", "set_c", "neana", "personal193", "mixed100"]))
s = load("stats_ablation_test.json")["results"]
display(pd.DataFrame(s).T[["n", "acc_a", "acc_b", "only_b", "only_a", "mcnemar_p"]]
        .rename(columns={"acc_a": "v2-c2c", "acc_b": "v3-passage", "only_b": "gained", "only_a": "lost"}))
print("hard conditions (built after the decoder was frozen):")
h = load("stats_ablation_hard.json")["results"]
display(pd.DataFrame(h).T[["n", "acc_a", "acc_b", "only_b", "only_a", "mcnemar_p"]]
        .rename(columns={"acc_a": "v2-c2c", "acc_b": "v3-passage", "only_b": "gained", "only_a": "lost"}))"""),
code("""# text-match threshold sensitivity on the tuning data (research/threshold_sweep.py)
display(pd.DataFrame(load("threshold_sweep.json")).T.round(3))"""),
md("""**B. Answer verifier (the course's three-model comparison).** Binary target: TrueVerse v3-passage's answer is wrong. Logistic regression, random forest and gradient boosting are tuned by grid search with leave-one-reciter-out cross-validation on development reciters, scored by average precision; the model with the best cross-validated score is selected before any test score is computed."""),
code("""import verifier
verifier.main()
rep = load("verifier_report.json")
display(pd.DataFrame(rep["models"]).T[["best_params", "cv_average_precision", "test_average_precision",
                                       "test_roc_auc", "test_f1", "test_precision", "test_recall"]])
display(pd.DataFrame(rep["baselines"]).T)
print("selected:", rep["selected"]); print(json.dumps(rep["operating_point"], indent=1))"""),

md("""## Phase V. Interpretation and visualisation"""),
code("""run("research/make_figures.py")
for f in ["fig_stress", "fig_verifier", "fig_live"]:
    if (FIG / f"png/{f}.png").exists():
        display(Image(str(FIG / f"png/{f}.png")))
display(pd.DataFrame(rep["permutation_importance"]).head(10))"""),
code("""b = load("bench_summary.json")
cols = ["model_mib", "site_packages_mib", "peak_rss_mib", "process_to_first_answer_s",
        "warm_median_s", "warm_p95_s", "decode_median_s", "fallback_decode_median_s", "seq_acc"]
display(pd.DataFrame(b).T[cols].astype(float).round(3))
print("decoder only, same cached inputs, one process:")
display(pd.DataFrame(load("bench_decode.json")).T.round(1))
live = load("live_sim.json")
display(pd.DataFrame(live["summary"]).T.round(3))"""),
md("""**Conclusion.** Scoring candidates in the recognizer's own spelling, retrieving passages by word position and checking the text gate against an aligner raised exact passage identification on held-out reciters from about 61% to 98% without a measurable loss on the earlier benchmarks. Most remaining misses on real recordings are verses with identical wording, which an isolated clip cannot resolve; the final decoder now returns every such location instead of picking one silently. The verifier and the compact runtime are the parts to carry into a phone build. See the report for limitations."""),
code("""run("research/make_tex.py")
print(open(FIG / "numbers.tex").read()[:1500])"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3 (quran-research .venv)", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "reports" / "final_report" / "trueverse_analysis.ipynb"
nbf.write(nb, out)
print("wrote", out)
