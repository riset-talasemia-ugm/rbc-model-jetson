"""Proses inferensi yang tetap hidup untuk aplikasi capture: model dimuat sekali, lalu satu gambar per permintaan.

Dijalankan oleh aplikasi dengan Python venv model (torch NVIDIA), bukan venv aplikasi:
    ~/venv-model/bin/python layanan.py

Protokol: satu JSON per baris.
- stdout baris pertama sesudah model dimuat: {"ok": true, "siap": true, "gpu": "...", "backend": "...", "detikMuat": 13.1}
  (gagal memuat: {"ok": false, "siap": false, "pesan": "..."} lalu keluar).
- stdin  {"path": "/folder/gambar.jpg"}
- stdout {"ok": true, "lebar": W, "tinggi": H, "detik": 5.2, "ambangMikrositPx": A, "bentuk": [...], "sel": [ann, ...]}
  ann = anotasi COCO dari proses_gambar (segmentation, bbox, area, category_id, atribut).
  Gagal: {"ok": false, "pesan": "..."}; proses tetap hidup.
Keluar saat stdin ditutup (aplikasi berhenti atau dimuat ulang). Log pustaka ke stderr, bukan stdout.

Jaringan Cellpose memakai engine TensorRT fp16 (trt/cellpose_prune30_fp16.engine, dibangun di perangkat ini dengan
trt/bangun_engine.sh) bila berkasnya ada; RBC_TRT=0 memaksa PyTorch. Engine gagal dimuat -> kembali ke PyTorch bfloat16,
alasannya di "backend".
"""
import json
import os
import sys
import time

# stdout hanya untuk protokol: print() dan peringatan pustaka (cellpose, torch) dialihkan ke stderr.
_keluar = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr


def kirim(obj):
    _keluar.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _keluar.flush()


def main():
    try:
        t = time.time()
        import cv2
        import numpy as np
        import torch

        from inferensi import BENTUK, ROOT, muat_model, proses_gambar

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        engine = ROOT / "trt" / "cellpose_prune30_fp16.engine"
        cp, backend = None, "PyTorch bfloat16"
        if torch.cuda.is_available() and engine.is_file() and os.environ.get("RBC_TRT", "1") != "0":
            try:
                from trt.trt_cellpose import pasang_trt

                cp, ensemble, ambang_a = muat_model(ROOT / "bobot", jaringan_cellpose=False)  # PyTorch tidak ke GPU
                pasang_trt(cp, engine)
                backend = "TensorRT fp16"
            except Exception as e:  # noqa: BLE001
                print(f"TensorRT gagal, kembali ke PyTorch: {e}", file=sys.stderr)
                cp = None
                backend = f"PyTorch bfloat16 (TensorRT gagal: {type(e).__name__})"
        if cp is None:
            cp, ensemble, ambang_a = muat_model(ROOT / "bobot")
        # Pemanasan: gambar pertama ±0,8 s lebih lambat (kernel, cache allocator). Citra sintetis seukuran citra kamera
        # (2592x1944) berisi lingkaran seukuran sel, supaya Cellpose menemukan sel dan ConvNeXt + pengolahan mask ikut
        # berjalan (derau acak tidak menghasilkan sel, gambar pertama tetap lambat). Hasilnya dibuang.
        sintetis = np.full((1944, 2592, 3), (235, 215, 220), np.uint8)
        for y in range(160, 1944 - 120, 300):
            for x in range(160, 2592 - 120, 300):
                cv2.circle(sintetis, (x, y), 115, (200, 120, 140), -1)
        proses_gambar(sintetis, cp, ensemble, ambang_a)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001 -- apa pun penyebabnya, aplikasi perlu pesannya
        kirim({"ok": False, "siap": False, "pesan": f"Gagal memuat model: {type(e).__name__}: {e}"})
        return 1
    kirim({"ok": True, "siap": True, "gpu": gpu, "backend": backend, "detikMuat": round(time.time() - t, 1)})

    for baris in sys.stdin:
        if not baris.strip():
            continue
        try:
            path = json.loads(baris)["path"]
            bgr = cv2.imread(path)
            if bgr is None:
                kirim({"ok": False, "pesan": f"Gagal membaca gambar: {path}"})
                continue
            t = time.time()
            _, anns = proses_gambar(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cp, ensemble, ambang_a)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()  # RAM bersama CPU/GPU: jangan tahan cache aktivasi di antara gambar
            kirim({"ok": True, "lebar": bgr.shape[1], "tinggi": bgr.shape[0], "detik": round(time.time() - t, 2),
                   "ambangMikrositPx": ambang_a, "bentuk": BENTUK, "sel": anns})
        except Exception as e:  # noqa: BLE001
            kirim({"ok": False, "pesan": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
