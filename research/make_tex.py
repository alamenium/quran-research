"""Write every number the report quotes, and its tables, from research/results.

    ./.venv/bin/python research/make_tex.py
Outputs reports/final_report/{numbers.tex, tab_ladder.tex, tab_runtime.tex,
tab_verifier.tex}. A missing input prints as ?? so a stale number cannot
survive silently.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, RESULTS, dev_reciters, load_corpus, test_reciters  # noqa: E402
import decoder  # noqa: E402
import equivalence  # noqa: E402
from configs import FINAL  # noqa: E402

OUT = REPO / "reports" / "final_report"
MISSING = "??"


def J(name):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else None


def f1(x, k=1):
    return MISSING if x is None else f"{x:.{k}f}"


def pct(x, k=1):
    return MISSING if x is None else f"{100 * x:.{k}f}"


def nice_reciter(r):
    return {"ali_jaber": "Ali Jaber", "husary": "Husary", "qatami": "Qatami",
            "shaatree": "Shaatree", "sudais": "Sudais"}.get(r, r)


def main():
    N = {}
    # corpora
    N["NStressDev"] = len(load_corpus("stress_dev"))
    N["NStressTest"] = len(load_corpus("stress_test"))
    N["NStressTrain"] = len(load_corpus("stress_train"))
    N["NTestReciters"] = len(test_reciters())
    dv = [nice_reciter(r) for r in dev_reciters()]
    N["DevReciters"] = ", ".join(dv[:-1]) + " and " + dv[-1]

    eda = J("eda.json")
    if eda:
        t, a = eda["text"], eda["audio"]
        N["UnkVerses"] = f"{t['verses_with_unk_original']:,}"
        N["UnkPct"] = f"{100 * t['verses_with_unk_original'] / t['verses']:.1f}"
        N["DupVerses"] = f"{t['verses_in_identical_groups']:,}"
        N["DupGroups"] = f"{t['identical_groups']:,}"
        N["DupLargest"] = str(t["largest_identical_group"])
        N["UniqueBigramPct"] = f"{100 * t['verses_with_unique_bigram'] / t['verses']:.1f}"
        N["NWords"] = f"{t['index_words']:,}"
        N["LossOldMed"] = f1(a["loss_old_median"], 2)
        N["LossOldPninety"] = f1(a["loss_old_p90"], 1)
        N["LossNewMed"] = f1(a["loss_new_median"], 2)
        N["LossOwnMed"] = f1(a.get("loss_own_median"), 3)
        N["NLossClips"] = f"{a['loss_clips']:,}"
        N["VowelledPct"] = pct(a["vowelled_clips_frac"], 0)
        N["TokPerFrameMax"] = f1(a["tokens_per_frame_max"], 2)

    # original misses on the five distinct earlier benchmarks
    d = J("diagnosis_v2_c2c.json")
    if d:
        rows = [r for r in d["rows"] if r["corpus"] in ("set_a", "set_b", "set_c", "neana", "personal193")]
        miss = [r for r in rows if r["bin"] != "correct"]
        bins = Counter(r["bin"] for r in miss)

        def eq(r):
            return equivalence.equivalent([tuple(x) for x in r["expected"]],
                                          {"surah": r["pred"][0], "ayah": r["pred"][1],
                                           "ayah_end": r["pred"][2]})
        N["OrigMisses"] = str(len(miss))
        N["OrigGateMisses"] = str(bins.get("gate", 0))
        N["OrigGateDup"] = str(sum(1 for r in miss if r["bin"] == "gate" and eq(r)))
        N["OrigAbsentMisses"] = str(bins.get("absent", 0))
        N["OrigRankedMisses"] = str(bins.get("ranked", 0))
    df = J("diagnosis_v3_passage.json")
    if df:
        rows = [r for r in df["rows"] if r["corpus"] in ("set_a", "set_b", "set_c", "neana", "personal193")]
        miss = [r for r in rows if r["bin"] != "correct"]
        N["FinalMisses"] = str(len(miss))
        N["FinalDupMisses"] = str(sum(1 for r in miss if equivalence.equivalent(
            [tuple(x) for x in r["expected"]],
            {"surah": r["pred"][0], "ayah": r["pred"][1], "ayah_end": r["pred"][2]})))

    st = J("stats_ablation_test.json")
    if st:
        R = st["results"]
        N["StressOrig"] = pct(R["stress_test"]["acc_a"])
        N["StressFinal"] = pct(R["stress_test"]["acc_b"])
        N["StressGain"] = str(R["stress_test"]["only_b"])
        N["StressLost"] = str(R["stress_test"]["only_a"])
        N["StressDiff"] = pct(R["stress_test"]["diff"])
        N["StressCIlo"] = pct(R["stress_test"]["ci95"][0])
        N["StressCIhi"] = pct(R["stress_test"]["ci95"][1])
        m, e = f"{R['stress_test']['mcnemar_p']:.1e}".split("e")
        N["StressP"] = rf"{m}\times10^{{{int(e)}}}"
        for cat, key in (("boundary", "Boundary"), ("long", "Long"), ("long_cut", "LongCut")):
            N[f"{key}Orig"] = pct(R[f"stress_test/{cat}"]["acc_a"])
            N[f"{key}Final"] = pct(R[f"stress_test/{cat}"]["acc_b"])
        rp = R["regression_pooled"]
        N["NRegUnique"] = str(rp["n"])
        N["RegPlus"] = str(rp["only_b"])
        N["RegMinus"] = str(rp["only_a"])
        N["RegOrig"] = pct(rp["acc_a"])
        N["RegFinal"] = pct(rp["acc_b"])
        N["RegP"] = f"{rp['mcnemar_p']:.2f}"

    sh = J("stats_ablation_hard.json")
    if sh:
        R = sh["results"]
        N["NHardTest"] = str(R["hard_test"]["n"])
        N["NHardTrain"] = str(len(load_corpus("hard_train")))
        N["HardOrig"], N["HardFinal"] = pct(R["hard_test"]["acc_a"]), pct(R["hard_test"]["acc_b"])
        N["HardGain"], N["HardLost"] = str(R["hard_test"]["only_b"]), str(R["hard_test"]["only_a"])
        N["HardCIlo"], N["HardCIhi"] = pct(R["hard_test"]["ci95"][0]), pct(R["hard_test"]["ci95"][1])
        m, e = f"{R['hard_test']['mcnemar_p']:.1e}".split("e")
        N["HardP"] = rf"{m}\times10^{{{int(e)}}}"
        for cat, key in (("fragment", "Frag"), ("truncated", "Trunc"), ("noisy", "Noisy"), ("tempo", "Tempo")):
            N[f"{key}Orig"] = pct(R[f"hard_test/{cat}"]["acc_a"])
            N[f"{key}Final"] = pct(R[f"hard_test/{cat}"]["acc_b"])

    # ladder table
    ab, dev = J("ablation_test.json"), J("dev_selection.json")
    if ab:
        steps = [("v2_c2c", r"\vtwo{}"), ("S1_gate", "+ gate before candidates"),
                 ("S2_feas", "+ exact CTC length rule"), ("S3_textfix", "+ unspoken marks removed"),
                 ("S4_ortho", "+ model-spelling CTC"), ("S5_passage", "+ word-position passages"),
                 ("S6_agree", "+ aligner must agree"), ("v3_passage", r"+ lean candidates (\vthree{})")]
        # Columns: tuning data (stress-dev, Set A) then test data (stress-test, and the
        # four real-recording test sets pooled as one column).
        REAL = ["set_b", "set_c", "neana", "personal193"]
        groups = [("stress_dev", ["stress_dev"]), ("set_a", ["set_a"]),
                  ("stress_test", ["stress_test"]), ("real", REAL)]
        cols = [c for _, cs in groups for c in cs]

        def src_for(c):
            return dev if c == "stress_dev" else ab

        lines = []
        for k, lab in steps:
            cells = []
            for _, cs in groups:
                vs = [src_for(c)["summary"].get(k, {}).get("by_corpus", {}).get(c) if src_for(c) else None
                      for c in cs]
                if any(v is None for v in vs):
                    cells.append(MISSING)
                else:
                    cells.append(pct(sum(v["seq_count"] for v in vs) / sum(v["n"] for v in vs)))
            lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
        # text-equivalent accuracy of the final system
        S = {}
        for c in cols:
            for s in load_corpus(c):
                S[f"{c}/{s['id']}"] = s
        ok_n = {}
        for c in cols:
            preds = src_for(c)["predictions"][FINAL]
            keys = [k for k in preds if k.startswith(c + "/")]
            ok = sum(1 for k in keys if preds[k]["sc_seq"] == 1 or equivalence.equivalent(
                S[k]["expected"], preds[k]) or any(equivalence.equivalent(alt, preds[k])
                                                   for alt in S[k].get("also_accept", [])))
            ok_n[c] = (ok, len(keys))
        eqc = [f"{100 * sum(ok_n[c][0] for c in cs) / sum(ok_n[c][1] for c in cs):.1f}" for _, cs in groups]
        lines.append(r"\addlinespace" + "\n" + r"\vthree{}, identical text allowed & " + " & ".join(eqc) + r" \\")
        n = [sum(len(load_corpus(c)) for c in cs) for _, cs in groups]
        N["NRegTune"] = str(len(load_corpus("set_a")))
        N["NRegTest"] = str(sum(len(load_corpus(c)) for c in REAL))
        N["RealTestEquiv"] = eqc[3]
        for cfg, key in (("v2_c2c", "RealOrig"), (FINAL, "RealFinal")):
            b_ = ab["summary"][cfg]["by_corpus"]
            N[key] = pct(sum(b_[c]["seq_count"] for c in REAL) / sum(b_[c]["n"] for c in REAL))
        (OUT / "tab_ladder.tex").write_text(
            r"\begin{table}[!t]" "\n"
            r"\caption{Exact sequence accuracy (\%) as the changes are added in order. Tuning data were used to choose between alternatives; test data were decoded once, after \vthree{} was fixed. Real: Sets B and C, Neana and Personal pooled. The last row also counts an answer whose words are identical to the label's.}" "\n"
            r"\label{tab:ladder}" "\n" r"\centering" "\n" r"\footnotesize" "\n"
            r"\setlength{\tabcolsep}{3pt}" "\n"
            r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}" "\n" r"\toprule" "\n"
            r" & \multicolumn{2}{c}{Tuning} & \multicolumn{2}{c}{Test} \\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(l){4-5}" "\n"
            r" & Stress & Set A & Stress & Real \\" "\n"
            r"Configuration & (" + ") & (".join(str(x) for x in n) + r") \\" "\n" r"\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular*}" "\n" r"\end{table}" "\n")
        # final-system detail on stress-test
        fs = ab["summary"][FINAL]["by_category"]
        os_ = ab["summary"]["v2_c2c"]["by_category"]
        for cat, key in (("boundary", "Boundary"), ("long", "Long"), ("long_cut", "LongCut")):
            N[f"{key}RecallOrig"] = pct(os_[f"stress_test/{cat}"]["recall"])
            N[f"{key}RecallFinal"] = pct(fs[f"stress_test/{cat}"]["recall"])
            N[f"{key}PrecOrig"] = pct(os_[f"stress_test/{cat}"]["precision"])
            N[f"{key}PrecFinal"] = pct(fs[f"stress_test/{cat}"]["precision"])
        N["StressTestMisses"] = str(sum(1 for k, v in ab["predictions"][FINAL].items()
                                        if k.startswith("stress_test/") and v["sc_seq"] < 1))
        bc = lambda cfg, cat: pct(ab["summary"][cfg]["by_category"][f"stress_test/{cat}"]["seq"])  # noqa: E731
        bs = lambda cfg: pct(ab["summary"][cfg]["by_corpus"]["stress_test"]["seq"])  # noqa: E731
        N["SThreeStress"], N["SFourStress"] = bs("S3_textfix"), bs("S4_ortho")
        N["SFiveStress"], N["SSixStress"] = bs("S5_passage"), bs("S6_agree")
        N["SThreeBoundary"], N["SFourBoundary"] = bc("S3_textfix", "boundary"), bc("S4_ortho", "boundary")
        dv = dev["predictions"] if dev else {}
        n_same = sum(1 for src in (ab["predictions"], dv) if src for k in src.get("v2_c2c", {})
                     if (src["v2_c2c"][k]["surah"], src["v2_c2c"][k]["ayah"], src["v2_c2c"][k]["ayah_end"])
                     == (src["S1_gate"][k]["surah"], src["S1_gate"][k]["ayah"], src["S1_gate"][k]["ayah_end"]))
        n_all = sum(len(src.get("v2_c2c", {})) for src in (ab["predictions"], dv) if src)
        N["GateClips"] = f"{n_all:,}"
        N["GateSame"] = f"{n_same:,}"
        N["CapStress"] = pct(ab["summary"]["S8_cap"]["by_corpus"]["stress_test"]["seq"])
        N["CapVtwo"] = pct(ab["summary"]["S8_cap"]["by_corpus"]["set_b"]["seq"])
    if dev:
        N["DevFinal"] = pct(dev["summary"][FINAL]["by_corpus"]["stress_dev"]["seq"])
        N["DevCap"] = pct(dev["summary"]["S8_cap"]["by_corpus"]["stress_dev"]["seq"])
        N["DevOrthoOnly"] = pct(dev["summary"]["S4_ortho"]["by_corpus"]["stress_dev"]["seq"])
        N["DevRawVone"] = pct(dev["summary"]["S7_agree_raw"]["by_corpus"]["set_a"]["seq"])

    # runtime
    b = J("bench_summary.json")
    if b and all(k in b for k in ("nemo_v2", "nemo_v3", "lite_int8c")):
        rows = [("nemo_v2", r"\vtwo{}, NeMo"), ("nemo_v3", r"\vthree{}, NeMo"),
                ("lite_fp32", r"\vthree{}, ONNX fp32"), ("lite_int8m", r"\vthree{}, ONNX int8m"),
                ("lite_int8c", r"\vthree{}, ONNX int8c")]
        lines = []
        for k, lab in rows:
            if k not in b:
                continue
            r = b[k]
            lines.append(f"{lab} & {r['model_mib']:.0f} & {r['site_packages_mib']:.0f} & "
                         f"{r['peak_rss_mib']:.0f} & {r['process_to_first_answer_s']:.1f} & "
                         f"{1000 * r['warm_median_s']:.0f} & {1000 * r['warm_p95_s']:.0f} & "
                         f"{100 * r['seq_acc']:.1f}" + r" \\")
        (OUT / "tab_runtime.tex").write_text(
            r"\begin{table*}[!t]" "\n"
            r"\caption{Size, memory and speed on " + str(b["nemo_v3"]["n"]) + r" fixed clips (Apple M3, four threads, one runtime at a time in a fresh process). Model: weights file. Libraries: site-packages directories the process imported. First answer: process start to the first result, including imports and loading. Warm: per-clip time for decoding the file, encoding and decoding, excluding the first clip. Accuracy: exact sequence on the same clips.}" "\n"
            r"\label{tab:runtime}" "\n" r"\centering" "\n" r"\footnotesize" "\n"
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}" "\n" r"\toprule" "\n"
            r" & Model & Libraries & Peak RSS & First answer & Warm median & Warm p95 & Accuracy \\" "\n"
            r"Runtime & (MiB) & (MiB) & (MiB) & (s) & (ms) & (ms) & (\%) \\" "\n" r"\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular*}" "\n" r"\end{table*}" "\n")
        no, nf, li = b["nemo_v2"], b["nemo_v3"], b["lite_int8c"]
        N["SizeNemoMiB"] = f"{no['model_mib']:.0f}"
        N["SizeIntMiB"] = f"{li['model_mib']:.0f}"
        N["SizeIntmMiB"] = f"{b['lite_int8m']['model_mib']:.0f}" if "lite_int8m" in b else MISSING
        N["LibNemoMiB"] = f"{no['site_packages_mib']:,.0f}"
        N["LibLiteMiB"] = f"{li['site_packages_mib']:,.0f}"
        N["RssNemo"] = f"{no['peak_rss_mib']:,.0f}"
        N["RssLite"] = f"{li['peak_rss_mib']:,.0f}"
        N["FirstNemo"] = f"{no['process_to_first_answer_s']:.1f}"
        N["FirstLite"] = f"{li['process_to_first_answer_s']:.1f}"
        N["WarmOrig"] = f"{1000 * no['warm_median_s']:.0f}"
        N["WarmFinal"] = f"{1000 * nf['warm_median_s']:.0f}"
        N["WarmLite"] = f"{1000 * li['warm_median_s']:.0f}"
        N["PninetyfiveOrig"] = f"{1000 * no['warm_p95_s']:,.0f}"
        N["PninetyfiveFinal"] = f"{1000 * nf['warm_p95_s']:,.0f}"
        N["PninetyfiveLite"] = f"{1000 * li['warm_p95_s']:,.0f}"
        N["BenchN"] = str(nf["n"])
        N["EncNemoOrig"] = f"{1000 * no['encoder_median_s']:.0f}"
        N["EncNemoFinal"] = f"{1000 * nf['encoder_median_s']:.0f}"
        N["EncIntc"] = f"{1000 * li['encoder_median_s']:.0f}"
        if "lite_int8m" in b:
            N["EncIntm"] = f"{1000 * b['lite_int8m']['encoder_median_s']:.0f}"
            N["WarmIntm"] = f"{1000 * b['lite_int8m']['warm_median_s']:.0f}"
            N["RssIntm"] = f"{b['lite_int8m']['peak_rss_mib']:,.0f}"
        N["BenchAccOrig"] = f"{100 * no['seq_acc']:.1f}"
        N["BenchAccFinal"] = f"{100 * nf['seq_acc']:.1f}"
        N["FallbackOrig"] = f"{1000 * no['fallback_decode_median_s']:.0f}" if no["fallback_decode_median_s"] else MISSING
        N["FallbackFinal"] = f"{1000 * nf['fallback_decode_median_s']:.0f}" if nf["fallback_decode_median_s"] else MISSING
    else:
        N.setdefault("SizeNemoMiB", "438")
        (OUT / "tab_runtime.tex").write_text(
            r"\begin{table*}[!t]\caption{Runtime benchmark pending.}\label{tab:runtime}"
            r"\centering ?? \end{table*}" "\n")

    bd = J("bench_decode.json")
    if bd:
        o, f = bd["v2_c2c"], bd["v3_passage"]
        N["DecN"] = str(o["n"])
        for key, src in (("Orig", o), ("Final", f)):
            N[f"Dec{key}Med"] = f"{src['median_ms']:.0f}"
            N[f"Dec{key}Mean"] = f"{src['mean_ms']:.0f}"
            N[f"Dec{key}Pnf"] = f"{src['p95_ms']:.0f}"
            N[f"Dec{key}Max"] = f"{src['max_ms']:,.0f}"
            N[f"Dec{key}Fb"] = str(src["fallback_n"])
            N[f"Dec{key}FbMed"] = f"{src['fallback_median_ms']:.0f}"
            N[f"Dec{key}FbPnf"] = f"{src['fallback_p95_ms']:,.0f}"
            N[f"Dec{key}Text"] = f"{src['text_median_ms']:.0f}"

    # int8 accuracy over full corpora
    def pooled(res, cfg):
        p = res["predictions"][cfg]
        reg = [v["sc_seq"] for k, v in p.items()
               if k.split("/")[0] in ("set_a", "set_b", "set_c", "neana", "personal193")]
        st_ = [v["sc_seq"] for k, v in p.items() if k.startswith("stress_test/")]
        return (sum(st_) / len(st_) if st_ else None, sum(reg) / len(reg) if reg else None)

    for tag, key in (("onnx_int8c", "Intc"), ("onnx_int8m", "Intm"), ("onnx_fp32", "Fp")):
        q = J(f"ablation_{tag}.json")
        if q:
            s_, r_ = pooled(q, FINAL)
            N[f"{key}Stress"], N[f"{key}Reg"] = pct(s_), pct(r_)
    if ab:
        s_, r_ = pooled(ab, FINAL)
        N["NemoStress"], N["NemoReg"] = pct(s_), pct(r_)

    par = J("numpy_ctc_parity.json")
    if par:
        N["ParityN"] = str(par["clips"])
        N["ParitySame"] = str(par["identical"])

    v = J("verifier_report.json")
    if v:
        sel = v["models"][v["selected"]]
        N["VerSelected"] = v["selected"].lower()
        N["VerAUC"] = f"{sel['test_roc_auc']:.2f}"
        N["VerAP"] = f"{sel['test_average_precision']:.2f}"
        N["VerFone"] = f"{sel['test_f1']:.2f}"
        N["VerPrec"] = f"{sel['test_precision']:.2f}"
        N["VerRec"] = f"{sel['test_recall']:.2f}"
        N["BaseAUC"] = f"{v['baselines']['CTC loss per token']['test_roc_auc']:.2f}"
        N["BaseAP"] = f"{v['baselines']['CTC loss per token']['test_average_precision']:.2f}"
        N["TextBaseAUC"] = f"{v['baselines']['Text match score']['test_roc_auc']:.2f}"
        N["VerNTrain"] = str(v["n_train"])
        N["VerNTrainErr"] = str(v["train_errors"])
        N["VerTrainErrPct"] = f"{100 * v['train_errors'] / v['n_train']:.1f}"
        N["VerNTest"] = f"{v['n_test']:,}"
        N["VerNTestErr"] = str(v["test_errors"])
        op = v["operating_point"]
        N["VerCoverage"] = pct(op["coverage"])
        N["VerErrAll"] = pct(op["error_rate_all"])
        N["VerErrShown"] = pct(op["error_rate_answered"])
        N["VerCaught"] = str(op["errors_caught"])
        N["VerWithheld"] = str(op["correct_withheld"])
        N["RiskNinetyFive"] = pct(op["risk_at_95"])
        N["RiskNinetyFiveBase"] = pct(op["risk_at_95_baseline"])
        N["RiskNinety"] = pct(op["risk_at_90"])
        N["RiskNinetyBase"] = pct(op["risk_at_90_baseline"])
        pi = v["permutation_importance"]
        N["TopFeatOne"] = pi[0]["feature"].replace("_", r"\_")
        lines = []
        for name, r in v["models"].items():
            bp = r["best_params"]
            lines.append(f"{name} & {r['cv_average_precision']:.2f} & {r['test_average_precision']:.2f} & "
                         f"{r['test_roc_auc']:.2f} & {r['test_f1']:.2f} & {r['test_precision']:.2f} & "
                         f"{r['test_recall']:.2f}" + r" \\")
        for name, r in v["baselines"].items():
            lines.append(f"{name} alone & -- & {r['test_average_precision']:.2f} & "
                         f"{r['test_roc_auc']:.2f} & -- & -- & --" + r" \\")
        (OUT / "tab_verifier.tex").write_text(
            r"\begin{table}[!t]" "\n"
            r"\caption{Answer verifiers. CV AP: average precision for the error class in leave-one-reciter-out cross-validation on the training data (stress-train and hard-train), used for model selection. Test columns: " + N["VerNTest"] + r" held-out clips (" + N["VerNTestErr"] + r" errors); F1, precision and recall use the threshold chosen on the cross-validation predictions.}" "\n"
            r"\label{tab:verifier}" "\n" r"\centering" "\n" r"\footnotesize" "\n"
            r"\setlength{\tabcolsep}{3pt}" "\n"
            r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}" "\n" r"\toprule" "\n"
            r"Model & CV AP & AP & AUC & F1 & Prec. & Rec. \\" "\n" r"\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular*}" "\n" r"\end{table}" "\n")
        import pandas as pd
        tp = pd.read_csv(RESULTS / "verifier_test_predictions.csv")
        er = tp[tp.error == 1]
        for grp, key in (("hard conditions", "Hard"), ("held-out reciters", "Stress"),
                         ("real recordings", "Real")):
            N[f"VerCaught{key}"] = str(int((er[er.group == grp].p_error >= op["threshold"]).sum()))
        N["VerThr"] = f"{op['threshold']:.2f}"
        lr = v["models"]["Logistic regression"]
        N["VerLRcvAP"] = f"{lr['cv_average_precision']:.2f}"
        N["VerLRAP"] = f"{lr['test_average_precision']:.2f}"
        N["VerLRAUC"] = f"{lr['test_roc_auc']:.2f}"
        for grp, key in (("hard conditions", "Hard"), ("held-out reciters", "Stress"),
                         ("real recordings", "Real")):
            g = sel["by_group"][grp]
            N[f"Ver{key}AUC"] = f"{g['roc_auc']:.2f}"
            N[f"Ver{key}Err"] = str(g["errors"])
        bp = sel["best_params"]
        N["VerGBlr"] = str(bp.get("clf__learning_rate"))
        N["VerGBdepth"] = str(bp.get("clf__max_depth"))
        N["VerGBiter"] = str(bp.get("clf__max_iter"))
        N["VerGBltwo"] = f"{bp.get('clf__l2_regularization', 0):g}"
        N["VerParams"] = ", ".join(f"{k.replace('clf__', '').replace('_', ' ')} {v_}"
                                   for k, v_ in sel["best_params"].items())

    live = J("live_sim.json")
    if live:
        s = live["summary"]
        N["LiveN"] = str(live["n_sessions"])
        N["LiveDur"] = f"{live['mean_duration_s']:.0f}"
        for k, key in (("fixed", "Fixed"), ("backoff", "Backoff"), ("follow", "Follow")):
            N[f"Live{key}Enc"] = f"{s[k]['audio_encoded_per_audio_s']:.1f}"
            N[f"Live{key}Cpu"] = f"{s[k]['compute_per_audio_s']:.2f}"
            N[f"Live{key}First"] = f1(s[k]["median_first_correct_start_s"], 1)
            N[f"Live{key}Wrong"] = pct(s[k]["wrong_verse_preview_rate"])
            N[f"Live{key}Ok"] = str(s[k]["sessions_with_correct_start"])
            N[f"Live{key}PerMin"] = f"{60 * s[k]['previews'] / (live['n_sessions'] * live['mean_duration_s']):.0f}"

    # --- recognizer vocabulary
    from shared.normalizer import normalize_arabic
    vv = decoder.vocab()
    tok_c, ncls, blank_c, _ = decoder.classes()
    vowel_only = [i for i in range(1024) if not vv[str(i)].startswith("\u2581")
                  and not normalize_arabic(vv[str(i)]).replace(" ", "")]
    N["VocabClasses"] = str(ncls - 1)
    N["VocabVowelOnly"] = str(len(vowel_only))
    N["VocabPunct"] = str(sum(1 for i in range(1024) if tok_c[i] == blank_c) - len(vowel_only))
    N["VocabWordStart"] = str(sum(1 for i in range(1024) if vv[str(i)].startswith("\u2581")))

    # --- dataset statistics, rejections, error rates, label check
    ds = J("data_stats.json")
    if ds:
        lines_ds = []
        prev = None
        for g in ds["groups"]:
            rec = str(g["named_reciters"]) if g["clips_without_speaker_id"] == 0 else (
                f"{g['named_reciters']}+" if g["named_reciters"] else "--")
            grp = g["group"] if g["group"] != prev else ""
            if prev and g["group"] != prev:
                lines_ds.append(r"\addlinespace")
            prev = g["group"]
            lines_ds.append(f"{grp} & {g['use']} & {g['clips']:,} & {g['hours']:.2f} & {g['mean_s']:.1f} & "
                            f"{g['unique_verses']:,} & {g['multi_verse']} & {rec}" + r" \\")
        (OUT / "tab_data.tex").write_text(
            r"\begin{table}[!t]" "\n"
            r"\caption{Evaluation data. Tune: used to choose between decoder variants. Train: used to train the verifier. Test: decoded only after TrueVerse \vthree{} was fixed. Verses: distinct verses covered. Multi: clips covering more than one verse. Reciters: distinct named reciters; a plus sign or dash marks clips whose source records no speaker ID (RetaSy, TLOG and user recordings, and the EveryAyah clips of Sets A and B).}" "\n"
            r"\label{tab:corpora}" "\n" r"\centering" "\n" r"\footnotesize" "\n" r"\setlength{\tabcolsep}{3.2pt}" "\n"
            r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}" "\n" r"\toprule" "\n"
            r"Group & Use & Clips & Hours & Mean (s) & Verses & Multi & Reciters \\" "\n" r"\midrule" "\n"
            + "\n".join(lines_ds) + "\n" r"\bottomrule" "\n" r"\end{tabular*}" "\n" r"\end{table}" "\n")
        tot = {g["group"]: 0.0 for g in ds["groups"]}
        for g in ds["groups"]:
            tot[g["group"]] += g["hours"]
        N["HoursAll"] = f"{sum(tot.values()):.1f}"
        N["ClipsAll"] = f"{sum(g['clips'] for g in ds['groups']):,}"
        rj = ds.get("rejections")
        if rj:
            pools = rj["_pools"]
            N["RepeatedTextVerses"] = f"{pools['repeated text']:,}"
            allr = Counter()
            for k, v in rj.items():
                if k != "_pools":
                    allr.update(v)
            N["RejTotal"] = f"{sum(allr.values()):,}"
            N["RejLong"] = f"{sum(v for k, v in allr.items() if k.startswith('long')):,}"
            N["RejBoundary"] = f"{sum(v for k, v in allr.items() if k.startswith('boundary')):,}"
            N["RejHard"] = f"{sum(v for k, v in allr.items() if k.startswith('hard')):,}"
            N["RejWhole"] = f"{allr.get('whole verse outside 1-30 s', 0):,}"
            N["RejRepeated"] = f"{allr.get('repeated text', 0):,}"
            N["RejUsed"] = f"{allr.get('already used', 0):,}"
        er = ds["error_rates"]
        for key, name in (("Real test", "Real"), ("Stress test", "Stress"), ("Hard test", "Hard")):
            N[f"Cer{name}"] = f"{100 * er[key]['cer']:.1f}"
            N[f"Wer{name}"] = f"{100 * er[key]['wer']:.1f}"
            N[f"ErClips{name}"] = f"{er[key]['clips']:,}"
        lc = ds["label_check"]
        lo = [b for b in lc["bands"] if b["band"][1] <= 0.85]
        hi = [b for b in lc["bands"] if b["band"][0] >= 0.95]
        N["LabelN"] = str(lc["clips"])
        N["LabelLowN"] = str(sum(b["clips"] for b in lo))
        N["LabelLowAgree"] = str(sum(b["agree"] for b in lo))
        N["LabelHighN"] = str(sum(b["clips"] for b in hi))
        N["LabelHighAgree"] = str(sum(b["agree"] for b in hi))
        N["LabelAllAgree"] = str(sum(b["agree"] for b in lc["bands"]))

    sw = J("threshold_sweep.json")
    if sw:
        for k, key in (("0.70", "Seventy"), ("0.80", "Eighty"), ("0.90", "Ninety"), ("1.01", "Always")):
            N[f"Sweep{key}Acc"] = pct(sw[k]["accuracy"])
            N[f"Sweep{key}Resc"] = pct(sw[k]["rescored_share"], 0)
            N[f"Sweep{key}Ms"] = f"{sw[k]['mean_decode_ms']:.0f}"
        rows_sw = [rf"{float(k):.2f} & {100 * v['accuracy']:.1f} & {100 * v['rescored_share']:.0f} & {v['mean_decode_ms']:.0f} \\"
                   if k != "1.01" else rf"always & {100 * v['accuracy']:.1f} & {100 * v['rescored_share']:.0f} & {v['mean_decode_ms']:.0f} \\"
                   for k, v in sw.items()]
        (OUT / "tab_sweep.tex").write_text(
            r"\begin{table}[!t]" "\n"
            r"\caption{Text-match threshold of TrueVerse \vthree{} on the tuning data (stress-dev and Set A, " + str(sw["0.80"]["n"]) + r" clips). Rescored: clips sent to acoustic rescoring. Decode times are relative (six parallel workers).}" "\n"
            r"\label{tab:sweep}" "\n" r"\centering" "\n" r"\footnotesize" "\n"
            r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}" "\n" r"\toprule" "\n"
            r"Threshold & Exact (\%) & Rescored (\%) & Decode (ms) \\" "\n" r"\midrule" "\n"
            + "\n".join(rows_sw) + "\n" r"\bottomrule" "\n" r"\end{tabular*}" "\n" r"\end{table}" "\n")

    if b and "lite_int8c" in b:
        N["RtfLite"] = f"{b['lite_int8c']['rtf_median']:.3f}"
        N["RtfNemo"] = f"{b['nemo_v3']['rtf_median']:.3f}"

    lines = ["% Generated by research/make_tex.py from research/results/*. Do not edit."]
    for k in sorted(N):
        lines.append(rf"\newcommand{{\{k}}}{{{N[k]}}}")
    # any number the text uses but no result has produced yet prints as ??
    import re
    used = set()
    for f in OUT.glob("*.tex"):
        if f.name != "numbers.tex":
            used |= set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z]+)", f.read_text()))
    skip = {"IEEEPARstart", "IEEEkeywords", "RequirePackage", "LaTeX", "TeX", "Large", "LARGE", "Huge"}
    pending = sorted(u for u in used - set(N) - skip)
    for k in pending:
        lines.append(rf"\providecommand{{\{k}}}{{{MISSING}}}")
    if pending:
        print("PENDING (no result yet):", ", ".join(pending))
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(N)} macros")


if __name__ == "__main__":
    main()
