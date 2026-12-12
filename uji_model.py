"""Uji kecepatan dan keluaran model ringan di Jetson: Cellpose prune30 + klasifikator ConvNeXt-atto.

    python uji_model.py --kode ~/sardjito-atribut-eksperimen --gambar ~/thalassemia-capture-app/contoh

Butuh kode riset (repo sardjito-atribut-eksperimen, commit 8dc0123) untuk praproses dan
prediksi; skrip ini hanya memuat bobot dan mengukur waktu. Model dasar Cellpose-SAM (cpsam)
diunduh otomatis oleh cellpose saat pertama (±1,2 GB, publik); atur lokasinya dengan
CELLPOSE_LOCAL_MODELS_PATH.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def muat_cellpose(bobot: Path):
    import torch
    from cellpose import models
    from atribut.kompresi_kd import prune_ffn

    cp = models.CellposeModel(gpu=torch.cuda.is_available())  # model dasar cpsam
    prune_ffn(cp.net, 0.3)  # bentuk lapisan hanya bergantung pada rasio; isinya ditimpa di bawah
    cp.net.load_state_dict(torch.load(bobot / "cellpose_prune30.pth", map_location="cpu", weights_only=False))
    return cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kode", type=Path, required=True, help="folder repo sardjito-atribut-eksperimen")
    ap.add_argument("--bobot", type=Path, default=ROOT / "bobot")
    ap.add_argument("--gambar", type=Path, required=True, help="folder JPG/PNG apusan")
    ap.add_argument("--keluar", type=Path, default=None, help="opsional: simpan sel per gambar (JSON)")
    a = ap.parse_args()
    sys.path.insert(0, str(a.kode.resolve()))

    import cv2
    import numpy as np
    import torch
    from atribut.klasifikator import muat
    from atribut.validasi_eksternal import proses_gambar

    rein = json.loads((ROOT / "reinhard.json").read_text(encoding="utf-8"))
    ambang_a = float(json.loads((ROOT / "ukuran.json").read_text(encoding="utf-8"))["model"]["A"]["ambang"])
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    t = time.time()
    cp = muat_cellpose(a.bobot)
    net = muat(a.bobot / "convnext_atto_nokd.pth", "convnext_atto")
    print(f"Model dimuat {time.time() - t:.1f} s")
    ensemble = [{"fold": 0, "net": net, "reinhard_fg": bool(rein.get("fg", False)),
                 "reinhard_target": (np.array(rein["mean"], np.float64), np.array(rein["std"], np.float64))}]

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
