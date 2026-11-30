"""Named decoder configurations. The ladder is cumulative: each step keeps
every change above it. Only stress_dev (5 reciters) and Set A were used to choose
between the alternatives marked "choice"; every other corpus is reported only.
"""
from decoder import Config

_base = dict(early_gate=True, feasibility="exact")

CONFIGS = {
    # TrueVerse v2-c2c (experiments/v2-c2c/run.py), the starting point
    "v2_c2c": Config(name="v2_c2c"),
    # S1. gate before building fallback candidates (speed; same answers)
    "S1_gate": Config(name="S1_gate", early_gate=True),
    # S2. exact CTC feasibility condition
    "S2_feas": Config(name="S2_feas", **_base),
    # S3. drop unspoken marks that tokenise to <unk>
    "S3_textfix": Config(name="S3_textfix", text_fix=True, **_base),
    # S4. score in the model's own spelling space
    "S4_ortho": Config(name="S4_ortho", text_fix=True, ctc_target="ortho", **_base),
    # S5. word-position passage candidates
    "S5_passage": Config(name="S5_passage", text_fix=True, ctc_target="ortho",
                         passage=True, **_base),
    # S6 choice: gate safeguard
    "S6_cap": Config(name="S6_cap", text_fix=True, ctc_target="ortho", passage=True,
                     gate_check="cap", **_base),
    "S6_agree": Config(name="S6_agree", text_fix=True, ctc_target="ortho", passage=True,
                       gate_check="agree", **_base),
    # S7 choice: total log-likelihood instead of per-token + span penalty
    "S7_cap_raw": Config(name="S7_cap_raw", text_fix=True, ctc_target="ortho", passage=True,
                         gate_check="cap", scoring="raw", **_base),
    "S7_agree_raw": Config(name="S7_agree_raw", text_fix=True, ctc_target="ortho", passage=True,
                           gate_check="agree", scoring="raw", **_base),
    # control: S4 with raw scoring and no passage search
    "C_ortho_raw": Config(name="C_ortho_raw", text_fix=True, ctc_target="ortho",
                          scoring="raw", **_base),
}

LADDER = ["v2_c2c", "S1_gate", "S2_feas", "S3_textfix", "S4_ortho", "S5_passage",
          "S6_cap", "S6_agree", "S7_cap_raw", "S7_agree_raw"]


# S8: speed. The S6/S7 variants with the lean candidate set and mode-aware
# spelling variants.
def _lean(cfg: Config, name: str) -> Config:
    import dataclasses
    return dataclasses.replace(cfg, name=name, cand_mode="lean", vowel_mode="auto")


for _k in ("S6_cap", "S7_cap_raw", "S7_agree_raw"):
    CONFIGS["S8_" + _k[3:]] = _lean(CONFIGS[_k], "S8_" + _k[3:])

# TrueVerse v3-passage: S6_agree with the lean candidate set. Chosen on
# stress_dev + Set A only (research/results/dev_selection.json): highest
# stress_dev exact-sequence accuracy (97.9%), no loss on Set A, fastest fallback.
CONFIGS["v3_passage"] = _lean(CONFIGS["S6_agree"], "v3_passage")
FINAL = "v3_passage"
