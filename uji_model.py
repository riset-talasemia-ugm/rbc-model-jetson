"""Uji kecepatan dan keluaran model ringan di Jetson: Cellpose prune30 + ConvNeXt-atto.

    python uji_model.py --gambar ~/thalassemia-capture-app/contoh

Model dasar Cellpose-SAM (cpsam) diunduh otomatis oleh cellpose saat pertama (±1,2 GB, publik);
atur lokasinya dengan CELLPOSE_LOCAL_MODELS_PATH.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from inferensi import ROOT, muat_model, proses_gambar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bobot", type=Path, default=ROOT / "bobot")
    ap.add_argument("--gambar", type=Path, required=True, help="folder JPG/PNG apusan")
    ap.add_argument("--keluar", type=Path, default=None, help="opsional: simpan sel per gambar (JSON)")
    a = ap.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    t = time.time()
    cp, ensemble, ambang_a = muat_model(a.bobot)
    print(f"Model dimuat {time.time() - t:.1f} s")

    gambar = sorted(p for p in a.gambar.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not gambar:
        raise SystemExit(f"Tidak ada gambar di {a.gambar}")
    waktu, hasil = [], {}
    for i, p in enumerate(gambar):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        cells, _ = proses_gambar(rgb, cp, ensemble, ambang_a)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t
        if i:  # gambar pertama = pemanasan
            waktu.append(dt)
        hipo = sum(c["p_hipokrom"] >= 0.5 for c in cells if not c["tepi"])
        print(f"{p.name}: {dt:.2f} s, {len(cells)} sel ({hipo} hipokrom){' [pemanasan]' if not i else ''}")
        hasil[p.name] = cells
    if waktu:
        print(f"Rata-rata tanpa pemanasan: {np.mean(waktu):.2f} s/gambar (n={len(waktu)})")
    if torch.cuda.is_available():
        print(f"Memori GPU puncak (PyTorch): {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
    if a.keluar:
        a.keluar.write_text(json.dumps(hasil), encoding="utf-8")


if __name__ == "__main__":
    main()
