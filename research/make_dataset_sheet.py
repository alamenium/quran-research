"""Dataset sources for the submission: a links sheet (PDF via LaTeX) and a
per-clip recipe CSV for the constructed corpora, so the audio itself never has
to be redistributed.

    ./.venv/bin/python research/make_dataset_sheet.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, CORPORA, REPO, dev_reciters, load_corpus  # noqa: E402

OUT = REPO / "reports" / "final_report"
BASE = "https://everyayah.com/data"
FOLDERS = {
    "alafasy": "Alafasy_128kbps", "husary": "Husary_128kbps",
    "abdul_basit": "Abdul_Basit_Murattal_64kbps", "sudais": "Abdurrahmaan_As-Sudais_64kbps",
    "shuraym": "Saood_ash-Shuraym_128kbps", "minshawy": "Minshawy_Murattal_128kbps",
    "maher": "Maher_AlMuaiqly_64kbps", "hudhaify": "Hudhaify_128kbps",
    "shaatree": "Abu_Bakr_Ash-Shaatree_128kbps", "ajamy": "ahmed_ibn_ali_al_ajamy_128kbps",
    "basfar": "Abdullah_Basfar_64kbps", "hani_rifai": "Hani_Rifai_64kbps",
    "ayyoub": "Muhammad_Ayyoub_128kbps", "jibreel": "Muhammad_Jibreel_128kbps",
    "qatami": "Nasser_Alqatami_128kbps", "dussary": "Yasser_Ad-Dussary_128kbps",
    "ali_jaber": "Ali_Jaber_64kbps", "budair": "Salah_Al_Budair_128kbps",
    "matroud": "Abdullah_Matroud_128kbps", "neana": "Ahmed_Neana_128kbps",
}
# corpus -> (group, use), the vocabulary of the report's data section
USE = {"stress_dev": ("Stress", "tune"), "stress_train": ("Stress", "train"),
       "stress_test": ("Stress", "test"), "hard_train": ("Hard", "train"),
       "hard_test": ("Hard", "test")}
TYPE = {"single": "whole verse", "degraded": "phone-quality audio",
        "boundary": "crosses a verse boundary", "long": "7-12 verses",
        "long_cut": "7-12 verses, cut mid-verse", "fragment": "phrase inside a verse",
        "truncated": "first seconds of a verse", "noisy": "heavy noise", "tempo": "changed tempo"}


def recipe_csv():
    path = OUT / "True_Verse_Constructed_Clips.csv"
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "group", "use", "type", "reciter", "verses", "source_urls", "sha256"])
        for corpus, (group, use) in USE.items():
            man = json.load(open(CORPORA / corpus / "manifest.json"))["samples"]
            meta = json.load(open(CACHE / "nemo" / corpus / "_meta.json"))
            for s in man:
                ev = s["expected_verses"]
                urls = ";".join(f"{BASE}/{FOLDERS[s['reciter']]}/{e['surah']:03d}{e['ayah']:03d}.mp3" for e in ev)
                span = f"{ev[0]['surah']}:{ev[0]['ayah']}" + (f"-{ev[-1]['ayah']}" if len(ev) > 1 else "")
                w.writerow([s["id"], group, use, TYPE[s["category"]], s["reciter"], span, urls,
                            meta[s["id"]]["sha256"]])
                n += 1
    return path, n


def sheet(n_clips):
    dev = set(dev_reciters())
    c = {k: len(load_corpus(k)) for k in ("v1", "v2", "v3", "neana", "personal193", *USE)}
    real_test = c["v2"] + c["v3"] + c["neana"] + c["personal193"]
    rows = "\n".join(
        rf"{r.replace('_', ' ').title()} & {'development' if r in dev else 'held out'} & "
        rf"\url{{{BASE}/{FOLDERS[r]}/}} \\" for r in sorted(FOLDERS))
    gh = "https://github.com/alamenium/quran-research"
    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[margin=2cm]{{geometry}}
\usepackage{{booktabs,tabularx,xurl}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{mathptmx}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{5pt}}
\begin{{document}}
{{\large\bfseries True Verse: data sources}}\\
Youssef Elkhayat \textbar{{}} ENG-500 Data Science for Engineers \textbar{{}} Kuwait University

\section*{{Sources}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}lX@{{}}}}
\toprule
Quran text & Al Quran Cloud Uthmani edition, 6,236 verses: \url{{https://alquran.cloud/api}} \\
Professional recitations & EveryAyah verse files: \url{{https://everyayah.com/}} \\
Learner recordings & RetaSy: \url{{https://huggingface.co/datasets/RetaSy/quranic_audio_dataset}} \\
Other real recordings & TLOG (needs a Hugging Face account): \url{{https://huggingface.co/datasets/tarteel-ai/tlog}} \\
Earlier test sets (v1--v3) & Tilawa repository: \url{{https://github.com/yazinsai/tilawa}} \\
Acoustic model & NVIDIA Arabic FastConformer, CC BY 4.0: \url{{https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0}} \\
\bottomrule
\end{{tabularx}}

\section*{{The three groups of clips}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}lXrrr@{{}}}}
\toprule
Group & Where it comes from & Tune & Train & Test \\
\midrule
Real & Five labelled sets of real recordings from the previous phase (EveryAyah, RetaSy, TLOG, one Neana set); v1 is the tuning set & {c['v1']} & -- & {real_test} \\
Stress & Cut from the 20 EveryAyah reciters below & {c['stress_dev']} & {c['stress_train']} & {c['stress_test']} \\
Hard & Cut from the same reciters, after the decoder was frozen & -- & {c['hard_train']} & {c['hard_test']} \\
\bottomrule
\end{{tabularx}}

Tuning and training clips come from v1 or the five development reciters; constructed test clips come from the fifteen held-out reciters. The file \texttt{{True\_Verse\_Constructed\_Clips.csv}} lists the {n_clips:,} stress and hard clips with their group, use, type, reciter, verses and source-file URLs, and \texttt{{research/build\_stress.py}} rebuilds them. The real recordings are listed in the Tilawa manifests and the project repository (\url{{{gh}}}).

\section*{{EveryAyah reciters}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}llX@{{}}}}
\toprule
Reciter & Role & Folder \\
\midrule
{rows}
\bottomrule
\end{{tabularx}}
\end{{document}}
"""
    tdir = OUT / "dataset_links"
    tdir.mkdir(exist_ok=True)
    (tdir / "dataset_links.tex").write_text(tex)
    subprocess.run(["tectonic", "dataset_links.tex"], cwd=tdir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (tdir / "dataset_links.pdf").replace(OUT / "True_Verse_Dataset_Links.pdf")


if __name__ == "__main__":
    p, n = recipe_csv()
    print("wrote", p, n)
    sheet(n)
    print("wrote", OUT / "True_Verse_Dataset_Links.pdf")
