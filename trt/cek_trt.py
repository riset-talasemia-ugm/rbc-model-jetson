"""Bandingkan keluaran Cellpose TensorRT dengan PyTorch (acuan) per sel, plus waktu dan memori.

    python trt/cek_trt.py --gambar <folder> --acuan trt/acuan_pytorch.json --buat-acuan   # 1. PyTorch (sekali)
    python trt/cek_trt.py --gambar <folder> --acuan trt/acuan_pytorch.json --engine trt/cellpose_prune30_fp16.engine

Dua proses terpisah supaya PyTorch dan TensorRT tidak di memori bersamaan (Orin Nano 8 GB). Sel dipasangkan dengan IoU
mask poligon >= 0,5 (pasangan terbaik, satu-satu). Gambar pertama = pemanasan untuk waktu, tetap dibandingkan.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))

from inferensi import ROOT, muat_model, proses_gambar  # noqa: E402


def jalankan(folder: Path, engine: Path | None, fp32: bool = False):
    cp, ensemble, ambang_a = muat_model(ROOT / "bobot", jaringan_cellpose=not engine)
    bs = 4
    if engine:
        from trt.trt_cellpose import pasang_trt
        pasang_trt(cp, engine)
    elif fp32:  # acuan presisi penuh: bobot fp32 asli berkas (muat_model menjadikannya bfloat16)
        cp.net.float()
        cp.net.load_state_dict(torch.load(ROOT / "bobot" / "cellpose_prune30.pth", map_location="cpu",
                                          weights_only=False))
        cp.net._dtype = torch.float32  # properti dtype Cellpose membaca _dtype (cellpose/vit.py)
        bs = 1  # fp32 batch 4 kehabisan memori di Orin Nano; keluaran tidak bergantung batch_size
    torch.cuda.reset_peak_memory_stats()
    hasil, waktu = {}, []
    for i, p in enumerate(sorted(q for q in folder.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png"))):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        torch.cuda.synchronize()
        t = time.time()
        _, anns = proses_gambar(rgb, cp, ensemble, ambang_a, batch_size=bs)
        torch.cuda.synchronize()
        if i:
            waktu.append(time.time() - t)
        hasil[p.name] = {"hw": list(rgb.shape[:2]), "anns": anns}
        print(f"{p.name}: {time.time() - t:.2f} s, {len(anns)} sel{' [pemanasan]' if not i else ''}")
    print(f"Rata-rata tanpa pemanasan: {np.mean(waktu):.2f} s/gambar; memori GPU PyTorch puncak "
          f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MB (engine TensorRT tidak terhitung di angka ini)")
    return hasil


def _mask(ann, hw):
    m = np.zeros(hw, np.uint8)
    pts = np.array(ann["segmentation"][0], np.float32).reshape(-1, 2)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def bandingkan(acuan: dict, uji: dict):
    total = {"acuan": 0, "uji": 0, "pasang": 0, "kelas_sama": 0, "iou": [], "dp": [], "dd": []}
    for nama, a in acuan.items():
        hw = tuple(a["hw"])
        A, B = a["anns"], uji[nama]["anns"]
        MA, MB = [_mask(x, hw) for x in A], [_mask(x, hw) for x in B]
        iou = np.zeros((len(A), len(B)))
        for i, (x, ma) in enumerate(zip(A, MA)):
            for j, (y, mb) in enumerate(zip(B, MB)):
                bx, by = x["bbox"], y["bbox"]
                if bx[0] > by[0] + by[2] or by[0] > bx[0] + bx[2] or bx[1] > by[1] + by[3] or by[1] > bx[1] + bx[3]:
                    continue
                inter = np.logical_and(ma, mb).sum()
                iou[i, j] = inter / max(1, np.logical_or(ma, mb).sum())
        pasang = []
        while iou.size and iou.max() >= 0.5:  # pasangan terbaik dulu, satu-satu
            i, j = np.unravel_index(iou.argmax(), iou.shape)
            pasang.append((i, j, iou[i, j]))
            iou[i, :] = 0
            iou[:, j] = 0
        sama = sum(A[i]["category_id"] == B[j]["category_id"] for i, j, _ in pasang)
        total["acuan"] += len(A)
        total["uji"] += len(B)
        total["pasang"] += len(pasang)
        total["kelas_sama"] += sama
        total["iou"] += [v for _, _, v in pasang]
        total["dp"] += [abs(A[i]["atribut"]["p_hipokrom"] - B[j]["atribut"]["p_hipokrom"]) for i, j, _ in pasang]
        total["dd"] += [abs(A[i]["atribut"]["diameter_px"] - B[j]["atribut"]["diameter_px"]) for i, j, _ in pasang]
        print(f"{nama}: sel {len(A)} vs {len(B)}, berpasangan {len(pasang)}, kelas sama {sama}/{len(pasang)}, "
              f"IoU median {np.median([v for _, _, v in pasang]) if pasang else 0:.3f}")
    iou = np.array(total["iou"])
    print(f"TOTAL: sel {total['acuan']} vs {total['uji']} ({total['uji'] - total['acuan']:+d}), berpasangan "
          f"{total['pasang']} ({100 * total['pasang'] / max(1, total['acuan']):.1f}% acuan), kelas sama "
          f"{total['kelas_sama']}/{total['pasang']} ({100 * total['kelas_sama'] / max(1, total['pasang']):.1f}%), "
          f"IoU median {np.median(iou):.3f} / p5 {np.percentile(iou, 5):.3f}, |dp_hipokrom| maks {max(total['dp']):.3f}, "
          f"|d diameter| median {np.median(total['dd']):.2f} px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gambar", type=Path)
    ap.add_argument("--acuan", type=Path, default=DIR / "acuan_pytorch.json")
    ap.add_argument("--buat-acuan", action="store_true", help="jalankan PyTorch dan simpan sebagai acuan")
    ap.add_argument("--engine", type=Path, default=None)
    ap.add_argument("--fp32", action="store_true", help="dengan --buat-acuan: Cellpose PyTorch fp32, bukan bfloat16")
    ap.add_argument("--banding", type=Path, default=None, help="bandingkan dua berkas hasil tanpa menjalankan model")
    a = ap.parse_args()
    if a.banding:
        bandingkan(json.loads(a.acuan.read_text(encoding="utf-8")), json.loads(a.banding.read_text(encoding="utf-8")))
        return
    if a.buat_acuan:
        a.acuan.write_text(json.dumps(jalankan(a.gambar, None, a.fp32)), encoding="utf-8")
        print(f"Acuan: {a.acuan}")
        return
    if not a.engine:
        raise SystemExit("--engine wajib (atau --buat-acuan)")
    hasil = jalankan(a.gambar, a.engine)
    (DIR / "hasil_trt.json").write_text(json.dumps(hasil), encoding="utf-8")
    bandingkan(json.loads(a.acuan.read_text(encoding="utf-8")), hasil)


if __name__ == "__main__":
    main()
