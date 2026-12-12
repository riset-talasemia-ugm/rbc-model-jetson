"""Cek bahwa inferensi.py memberi keluaran yang sama dengan kode riset asli (butuh akses repo privat).

    python cek_kesetaraan.py --kode ~/sardjito-atribut-eksperimen --gambar ~/thalassemia-capture-app/contoh

Model (Cellpose prune30 + ConvNeXt-atto) dimuat sekali lewat inferensi.muat_model, lalu tiap gambar diproses
dengan proses_gambar salinan dan proses_gambar asli. Cellpose dijalankan dua kali per gambar (sekali per versi),
jadi galat pembulatan GPU bisa muncul; skrip juga membandingkan asli dengan asli sebagai patokan.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def beda(a: list[dict], b: list[dict]) -> float:
    """Selisih mutlak terbesar antar sel (jumlah sel atau kelas berbeda -> inf)."""
    if len(a) != len(b) or any(x["category_id"] != y["category_id"] or x["tepi"] != y["tepi"] for x, y in zip(a, b)):
        return float("inf")
    if not a:
        return 0.0
    v = lambda c: np.r_[c["F"], c["skor"], c["p_hipokrom"], c["p_bentuk"]]
    return float(max(np.abs(v(x) - v(y)).max() for x, y in zip(a, b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kode", type=Path, required=True, help="folder repo sardjito-atribut-eksperimen")
    ap.add_argument("--gambar", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(1, str(a.kode.resolve()))
    import inferensi
    from atribut import validasi_eksternal as asli

    cp, ensemble, ambang_a = inferensi.muat_model()
    gagal = False
    for p in sorted(x for x in a.gambar.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        c_salin, n_salin = inferensi.proses_gambar(rgb, cp, ensemble, ambang_a)
        c_asli, n_asli = asli.proses_gambar(rgb, cp, ensemble, ambang_a)
        c_asli2, _ = asli.proses_gambar(rgb, cp, ensemble, ambang_a)
        d, d0 = beda(c_salin, c_asli), beda(c_asli2, c_asli)
        sama_ann = n_salin == n_asli
        print(f"{p.name}: {len(c_salin)} sel | salinan vs asli {d:.2e} | asli vs asli {d0:.2e} | anotasi identik {sama_ann}")
        gagal |= d > max(d0, 1e-6) or (d0 == 0 and not sama_ann)
    print("GAGAL: salinan berbeda dari asli" if gagal else "LOLOS: salinan setara dengan asli")
    sys.exit(1 if gagal else 0)


if __name__ == "__main__":
    main()
