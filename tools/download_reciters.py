"""Download full-Quran recitations for 20 distinct Hafs reciters into
data/reciters/<key>/{surah:03d}{ayah:03d}.mp3.

- Resumable: skips files already on disk.
- Cannot hang: global socket timeout + finite retries.
- Disk-guarded: stops cleanly if free space drops below MIN_FREE_GB.
- Reuses already-downloaded Alafasy + Husary via hardlinks (no re-download).
"""
import json
import os
import shutil
import socket
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

socket.setdefaulttimeout(30)

# Repo root: this file lives at <root>/tools/, so the root is one level up.
# The shared multi-reciter dataset (gitignored, ~25GB) lives at repo-root
# data/reciters.
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "reciters"
BASE = "https://everyayah.com/data"
MIN_FREE_GB = 2.5
WORKERS = 10

# clean key -> EveryAyah folder (20 distinct reciters, deduped, Hafs, complete)
RECITERS = {
    "alafasy": "Alafasy_128kbps",
    "husary": "Husary_128kbps",
    "abdul_basit": "Abdul_Basit_Murattal_64kbps",
    "sudais": "Abdurrahmaan_As-Sudais_64kbps",
    "shuraym": "Saood_ash-Shuraym_128kbps",
    "minshawy": "Minshawy_Murattal_128kbps",
    "maher": "Maher_AlMuaiqly_64kbps",
    "hudhaify": "Hudhaify_128kbps",
    "shaatree": "Abu_Bakr_Ash-Shaatree_128kbps",
    "ajamy": "ahmed_ibn_ali_al_ajamy_128kbps",
    "basfar": "Abdullah_Basfar_64kbps",
    "hani_rifai": "Hani_Rifai_64kbps",
    "ayyoub": "Muhammad_Ayyoub_128kbps",
    "jibreel": "Muhammad_Jibreel_128kbps",
    "qatami": "Nasser_Alqatami_128kbps",
    "dussary": "Yasser_Ad-Dussary_128kbps",
    "ali_jaber": "Ali_Jaber_64kbps",
    "budair": "Salah_Al_Budair_128kbps",
    "matroud": "Abdullah_Matroud_128kbps",
    "neana": "Ahmed_Neana_128kbps",
}

VERSES = [(v["surah"], v["ayah"]) for v in json.load(open(ROOT / "data" / "quran.json"))]


def free_gb():
    return shutil.disk_usage(str(ROOT)).free / 1e9


def reuse_existing(key, dest_dir):
    """Optionally hardlink a pre-existing local audio dir into the dataset.

    Set RECITER_REUSE_DIR to a folder containing <key>/ subdirs of mp3s to avoid
    re-downloading. No-op if unset (the normal path: download straight into
    data/reciters/<key>/).
    """
    base = os.getenv("RECITER_REUSE_DIR")
    if not base:
        return 0
    src = Path(base) / key
    if not src.exists():
        return 0
    n = 0
    for mp3 in src.glob("*.mp3"):
        dst = dest_dir / mp3.name
        if not dst.exists():
            try:
                os.link(mp3, dst)
                n += 1
            except OSError:
                shutil.copy2(mp3, dst)
                n += 1
    return n


def dl_one(folder, surah, ayah, dest_dir):
    fn = f"{surah:03d}{ayah:03d}.mp3"
    dest = dest_dir / fn
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    for _ in range(2):
        try:
            urllib.request.urlretrieve(f"{BASE}/{folder}/{fn}", str(dest))
            if dest.stat().st_size > 0:
                return "ok"
        except Exception:
            dest.unlink(missing_ok=True)
    return "fail"


def main():
    DATASET.mkdir(parents=True, exist_ok=True)
    print(f"[reciters] start, free={free_gb():.1f}GB, {len(RECITERS)} reciters", flush=True)
    for key, folder in RECITERS.items():
        dest_dir = DATASET / key
        dest_dir.mkdir(parents=True, exist_ok=True)
        if key in ("alafasy", "husary"):
            linked = reuse_existing(key, dest_dir)
            print(f"[{key}] reused {linked} existing files (hardlink)", flush=True)
        have = len(list(dest_dir.glob("*.mp3")))
        if have >= len(VERSES):
            print(f"[{key}] complete ({have}); skip", flush=True)
            continue
        print(f"[{key}] {folder}: {have}/{len(VERSES)} present, downloading rest...", flush=True)
        t0 = time.time()
        ok = skip = fail = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(dl_one, folder, s, a, dest_dir) for s, a in VERSES]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                ok += r == "ok"; skip += r == "skip"; fail += r == "fail"
                if i % 1000 == 0:
                    fg = free_gb()
                    print(f"  [{key}] {i}/{len(VERSES)} ok={ok} skip={skip} fail={fail} free={fg:.1f}GB", flush=True)
                    if fg < MIN_FREE_GB:
                        print(f"!! DISK LOW ({fg:.1f}GB), stopping so we dont fill the disk", flush=True)
                        sys.exit(2)
        print(f"[{key}] DONE ok={ok} skip={skip} fail={fail} in {(time.time()-t0)/60:.1f}min free={free_gb():.1f}GB", flush=True)
    # Summary
    print("\n[reciters] SUMMARY:", flush=True)
    for key in RECITERS:
        n = len(list((DATASET / key).glob("*.mp3")))
        print(f"  {key:14s} {n}/{len(VERSES)}", flush=True)
    print("ALL_RECITERS_DONE", flush=True)


if __name__ == "__main__":
    main()
