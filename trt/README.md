# TensorRT fp16 untuk Cellpose prune30

Jaringan Cellpose-SAM (encoder ViT-L dipangkas 30% + kepala flow) dijalankan sebagai engine TensorRT fp16. Tiling,
flow -> mask, ConvNeXt-atto, dan semua sisanya tetap kode yang sama (`inferensi.py`, Cellpose 4.2.1.1).
Dikerjakan dan diukur di Jetson Orin Nano 8 GB, JetPack 6.2.1, TensorRT 10.3, CUDA 12.6, mode 25W (2026-12-12).

## Hasil

Enam gambar `contoh/` aplikasi capture (2592x1944), gambar pertama = pemanasan (tidak masuk rata-rata waktu):

| Cellpose | s/gambar | Sel | Kelas sama dengan fp32 | IoU mask median / p5 |
|---|---|---|---|---|
| PyTorch fp32 (acuan presisi penuh) | 6,33 | 462 | acuan | acuan |
| PyTorch bfloat16 (bawaan Cellpose, dipakai sebelumnya) | 5,46 | 460 | 452/460 (98,3%) | 0,994 / 0,974 |
| **TensorRT fp16** | **3,1-3,3** | 462 | **461-462/462 (99,8-100%)** | **1,000 / 0,993** |

- **±40% lebih cepat** dari PyTorch bfloat16, dan **lebih dekat ke fp32**: fp16 punya 10 bit mantissa, bfloat16 7 bit.
  Patokan lama "78, 71, 59 sel" adalah hasil bfloat16; fp32 dan TensorRT: 78, **72**, 59.
- Dua engine dibangun terpisah: 461/462 (satu sel contoh-05 beda kelas) dan 462/462; |selisih p_hipokrom| maks
  0,23-0,24 pada satu sel. Waktu sedikit berbeda antar-build (TensorRT memilih ulang kernel).
- Lewat aplikasi capture: 3,2-3,4 s per gambar (PyTorch 5,4 s), RAM sistem 4,8 GB vs 5,7 GB.
- Muat `layanan.py` ±16-18 s termasuk pemanasan (kerangka ViT-L acak tidak lagi dibangun, -4 s; citra sintetis
  berisi lingkaran seukuran sel memanaskan semua tahap, jadi gambar pertama pengguna sudah ±3,2 s). Aplikasi memuatnya
  di latar begitu dibuka.
- Memori: PyTorch tinggal ConvNeXt + aktivasi (puncak 223 MB vs 947 MB), engine ±480 MB.
- Sebelum TensorRT, encoder ViT memakan 84% waktu (4,32 dari 5,16 s; 12 tile 256x256 per gambar, 4 tile per
  panggilan). Flow -> mask 0,32 s, ConvNeXt-atto 0,16 s, poligon 0,01 s: bagian ini tidak berubah.

Belum diuji: data Sardjito (hanya enam gambar contoh), mode MAXN_SUPER, dan akurasi terhadap anotasi (yang diukur
hanya kesamaan dengan PyTorch).

## Unduh engine siap pakai

Untuk **Jetson Orin Nano, JetPack 6.2.1, TensorRT 10.3.0** (sama dengan perangkat pembangunnya) engine tersedia di
Release [`trt-v0.1.0-orin-nano-jp6.2.1`](../../../releases/tag/trt-v0.1.0-orin-nano-jp6.2.1) (480 MB, terlalu besar
untuk git):
```bash
bash trt/unduh_engine.sh      # cek papan dan versi TensorRT, unduh, cek SHA256 (SHA256SUMS_ENGINE)
```
Papan atau versi TensorRT lain: skrip menolak, bangun sendiri (di bawah). Sesudah memperbarui JetPack, bangun ulang.
Tetap jalankan `cek_trt.py` sekali sesudah mengunduh.

## Membangun engine

Engine terikat pada GPU dan versi TensorRT: **bangun di perangkat yang memakainya**, jangan disalin antar-perangkat
dan tidak di-commit ke git (`.gitignore`; salinan Orin Nano ada di Release). Tutup aplikasi capture dan browser dulu (perlu ±4 GB RAM bebas).

```bash
source ~/venv-model/bin/activate
cd ~/rbc-model-jetson
bash trt/bangun_engine.sh     # ekspor ONNX -> ONNX fp16 -> trtexec; Orin Nano ±2-3 menit
```

| Berkas | Isi |
|---|---|
| `ekspor_onnx.py` | `cp.net` -> `cellpose_prune30.onnx` (932 MB), bobot fp32 asli berkas, opset 17, batch dinamis |
| `ke_fp16.py` | ONNX fp16 (467 MB); LayerNorm/ReduceMean/Pow/Sqrt/Softmax tetap fp32, masukan/keluaran fp32 |
| `bangun_engine.sh` | semua langkah, `trtexec --stronglyTyped`, profil batch 1-4 |
| `trt_cellpose.py` | `pasang_trt(cp, engine)`: ganti `cp.net` dengan engine, stream CUDA sendiri |
| `cek_trt.py` | bandingkan per sel (IoU mask, kelas, p_hipokrom, diameter) + waktu |

Cek sesudah membangun (acuan fp32 sekali per perangkat, ±1 menit):
```bash
python trt/cek_trt.py --gambar ~/thalassemia-capture-app/contoh --acuan trt/acuan_fp32.json --buat-acuan --fp32
python trt/cek_trt.py --gambar ~/thalassemia-capture-app/contoh --acuan trt/acuan_fp32.json --engine trt/cellpose_prune30_fp16.engine
```
Terima bila: jumlah sel sama, semua sel berpasangan, kelas sama >= 99%, IoU median >= 0,99.

`layanan.py` memakai engine otomatis bila `trt/cellpose_prune30_fp16.engine` ada (`"backend": "TensorRT fp16"` di
baris siap); `RBC_TRT=0` memaksa PyTorch. Engine gagal dimuat -> PyTorch bfloat16, alasannya di `backend` dan stderr.

## Kendala yang ditemui (Orin Nano 8 GB)

- **ONNX fp32 + `--fp16` kehabisan memori** saat build (Myelin memegang bobot fp32 dan fp16 sekaligus, blok 486 MB
  gagal). Solusi: bobot fp16 di ONNX (`ke_fp16.py`) + `--stronglyTyped`.
- **`Div` tidak boleh dibiarkan fp32**: `Div` juga dipakai di koordinat relative-position attention, tipe campur
  Float/Half -> parsing gagal.
- **Ekspor ONNX dengan contoh batch 4 fp32 kehabisan memori**: contoh batch 1, batch tetap dinamis.
- **Engine tidak bisa dimuat selagi jaringan PyTorch masih di GPU**: `pasang_trt` melepas PyTorch dulu.
- **Membangun jaringan PyTorch di GPU lalu menggantinya gagal bila aplikasi dan browser berjalan** (NVML assert /
  NvMap error 12 saat memuat): `muat_model(..., jaringan_cellpose=False)` membuat kerangka Cellpose di CPU tanpa bobot,
  device tetap GPU. Dipakai `layanan.py` dan `cek_trt.py`; diuji dengan aplikasi + Chromium terbuka.
- trtexec memuat ulang engine sesudah build dan kehabisan memori ("Engine deserialization failed"); berkasnya tetap
  jadi, maka `--skipInference`.
- Peringatan TensorRT "layernorm ... FP16 ... may cause overflow" pada build pertama: `LayerNorm2d` SAM ditulis manual
  (ReduceMean/Pow/Sqrt), maka operasi itu dipaksa fp32.

Bergantung pada `cellpose==4.2.1.1` (`core._forward` memakai `net.device`, `net.dtype`, `net.eval()`, `net(X)[:2]`) dan
TensorRT 10.x. Versi lain: bangun ulang dan jalankan `cek_trt.py`.
