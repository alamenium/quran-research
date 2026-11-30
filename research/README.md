# research/ - final-report experiments

Everything behind `reports/final_report/main.tex`. Run from the repository root
with the project venv (`./.venv/bin/python`). The acoustic model runs once per
clip; every decoder variant is then scored on the same cached log-probabilities.

## Order

```bash
# 0. inputs: data/reciters/ (tools/download_reciters.py), yazin/ (upstream corpora)
# 1. build the constructed corpora from the 20-reciter archive
./.venv/bin/python research/build_stress.py      # stress_dev/test/train, hard_train/test
# 2. cache CTC log-probs (NeMo checkpoint, ~0.3 s per clip on an M3)
./.venv/bin/python research/cache_logprobs.py v1 v2 v3 neana personal193 mixed100 \
    stress_dev stress_test stress_train hard_train hard_test
# 3. confirm the reimplementation equals experiments/c2c-direct/run.py
./.venv/bin/python research/check_reproduction.py               # 876/876 identical
# 4. choose between alternatives on stress_dev + v1 only
./.venv/bin/python research/run_ablation.py --corpora stress_dev v1 --out dev_selection \
    --configs original S1_gate S2_feas S3_textfix S4_ortho C_ortho_raw S5_passage S6_cap S6_agree \
              S7_cap_raw S7_agree_raw S8_cap S8_agree S8_cap_raw S8_agree_raw
# 5. decode the test corpora once with the fixed ladder
./.venv/bin/python research/run_ablation.py --corpora stress_test v1 v2 v3 neana personal193 mixed100 \
    --out ablation_test --configs original S1_gate S2_feas S3_textfix S4_ortho S5_passage S6_agree S8_cap S8_agree
./.venv/bin/python research/stats.py ablation_test              # McNemar + speaker bootstrap
# hard conditions, built after the decoder was frozen
./.venv/bin/python research/run_ablation.py --configs original S8_agree --corpora hard_test --out ablation_hard
./.venv/bin/python research/stats.py ablation_hard
./.venv/bin/python research/diagnose.py original                # miss taxonomy
./.venv/bin/python research/diagnose.py S8_agree
# 6. exploratory analysis and the answer verifier
./.venv/bin/python research/eda.py
./.venv/bin/python research/features.py
./.venv/bin/python research/verifier.py                          # saves results/verifier_model.joblib
# 7. compact runtime
./.venv/bin/python research/export_onnx.py                      # fp32, int8m, int8c
./.venv/bin/python research/cache_lite.py int8c stress_test v1 v2 v3 neana personal193
./.venv/bin/python research/run_ablation.py --tag onnx_int8c --configs S8_agree \
    --corpora stress_test v1 v2 v3 neana personal193 --out ablation_onnx_int8c
./.venv/bin/python research/check_numpy_ctc.py                  # NumPy vs PyTorch CTC answers
./.venv/bin/python research/bench_runtime.py                    # run on an idle machine
./.venv/bin/python research/bench_decode.py                     # decoder-only timing
# 8. live-preview policies
./.venv/bin/python research/live_sim.py
# 9. figures, tables and every number quoted in the report
./.venv/bin/python research/make_figures.py
./.venv/bin/python research/make_tex.py
cd reports/final_report && tectonic main.tex
# 10. the course notebook (loads the saved results; RUN_HEAVY=True reruns steps 1-6)
./.venv/bin/python research/build_notebook.py
./.venv/bin/python research/run_notebook.py reports/final_report/true_verse_analysis.ipynb
```

## Files

| file | what |
|---|---|
| `common.py` | paths, corpus loaders, the upstream scorer (unchanged), model + cache helpers, reciter split |
| `decoder.py` | c2c-direct on cached log-probs, with one switch per change (`Config`) |
| `configs.py` | the named configurations; `FINAL` is the one chosen on dev data |
| `orthography.py` | Uthmani -> standard spelling (plain and vowelled) |
| `equivalence.py` | word-for-word identical verse ranges (text-equivalent metric) |
| `build_stress.py` | single / degraded / boundary / long / long-cut clips, and the hard-conditions fragment / truncated / noisy / tempo clips |
| `lite_runtime.py` | NumPy front end, ONNX Runtime encoder, NumPy CTC (scaled forward algorithm) |
| `check_reproduction.py`, `check_numpy_ctc.py` | reimplementation = original; NumPy CTC = PyTorch CTC answers |
| `bench_worker.py`, `bench_runtime.py`, `bench_decode.py` | cold start, warm latency, peak RSS, imported size; decoder-only timing |
| `features.py`, `verifier.py` | verifier dataset, three tuned classifiers, risk-coverage |
| `live_sim.py` | fixed / backoff / follow preview policies |
| `make_figures.py`, `make_tex.py` | report figures, tables and `numbers.tex` |
| `build_notebook.py`, `run_notebook.py` | write and execute the course notebook |

The final decoder for applications is `experiments/true-verse/run.py` (same `predict()` interface as `c2c-direct`). It also returns `same_text` (word-for-word identical locations) and, when scikit-learn and the saved verifier are available, `p_error` and `show`.

`cache/`, `corpora/` and `lite/*.onnx` are regenerable and git-ignored.
