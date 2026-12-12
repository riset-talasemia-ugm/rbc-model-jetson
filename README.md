# rbc-model-jetson

Model ringan morfologi eritrosit (riset talasemia) untuk diuji di NVIDIA Jetson Orin Nano.
Model masih tahap riset: **bukan alat diagnosis**, hasilnya belum divalidasi untuk keputusan klinis.

Alur: **Cellpose-SAM dipangkas 30%** (segmentasi sel) → crop sel → normalisasi warna Reinhard (statistik piksel sel) → **ConvNeXt-atto** (warna: hipokrom/normokrom; bentuk: 10 kelompok multi-label) → ukuran dari luas mask → kelas turunan.

Sumber: run 28 pasien `sardjito-atribut-eksperimen@8dc0123`, fold 0 (`kompresi_kd_reinhard_fg/20261211-8dc0123`).

Alternatif dua tahap tanpa Cellpose (YOLO26n-seg + mobilenetv3_small, bobot ±12 MB di git): folder [`yolo_2stage/`](yolo_2stage/README.md). Aplikasi capture masih memakai pipeline Cellpose di bawah.

## Berkas

Bobot ada di [Release `v0.1.0-8dc0123`](../../releases/tag/v0.1.0-8dc0123) (Cellpose > 100 MB, tidak bisa disimpan di git):

```bash
bash unduh.sh          # ke bobot/, cek SHA256SUMS
```

| Berkas | Isi | Ukuran |
|---|---|---|
| `cellpose_prune30.pth` | `state_dict` Cellpose-SAM sesudah FFN dipangkas 30% + fine-tune | 977 MB |
| `convnext_atto_nokd.pth` | klasifikator atribut ConvNeXt-atto (dua kepala: warna, bentuk) | 14 MB |

Di repo: `inferensi.py` (kode inferensi, berdiri sendiri), `layanan.py` (proses untuk aplikasi capture), `uji_model.py`, `cek_kesetaraan.py`, `reinhard.json` (target warna LAB, `fg: true`), `ukuran.json` (ambang diameter mikrosit), `ringkasan_kompresi_kd.csv` (semua varian kompresi), `SHA256SUMS`.

## Mengapa varian ini

Di data uji fold 0 (RTX 4090, mask Cellpose asli), ConvNeXt-atto tanpa distilasi punya kappa warna dan F1 bentuk makro tertinggi di antara varian yang tidak merusak bentuk (kappa/F1 0-1):

| Klasifikator | Ukuran | Kappa warna | F1 bentuk makro |
|---|---|---|---|
| ConvNeXt-tiny FP32 (asli, tidak disertakan) | 106 MB | 0,562 | 0,401 |
| **ConvNeXt-atto tanpa KD (disertakan)** | 13 MB | 0,603 | 0,441 |
| ConvNeXt-atto KD FP16 | 6,5 MB | 0,601 | 0,403 |
| pruning 30% | 52 MB | 0,626 | 0,262 |

Varian lain ada di `ringkasan_kompresi_kd.csv`. Satu fold saja, tanpa selang kepercayaan: selisih kecil belum tentu nyata.
**Belum pernah diukur:** pasangan `cellpose_prune30` + ConvNeXt-atto (angka di atas memakai Cellpose asli), dan semua angka di Jetson.

## Uji di Jetson

Butuh PyTorch NVIDIA untuk JetPack, `cellpose==4.2.1.1`, `timm==1.0.31`, `opencv-python-headless`, `scipy`. Tidak butuh repo riset.

```bash
python uji_model.py --gambar ~/thalassemia-capture-app/contoh
```

Keluaran: detik per gambar (gambar pertama = pemanasan), jumlah sel dan sel hipokrom per gambar, memori GPU puncak.
Di laptop RTX 3050: 78, 71, 59 sel pada tiga gambar `contoh/` aplikasi, ±5-12 s per gambar, memori GPU puncak 1.760 MB.
Di Jetson Orin Nano 8 GB (JetPack 6.2.1, mode 25W): jumlah sel sama, 5,3 s per gambar, memori GPU puncak 947 MB, muat model ±12 s.

Memori (Orin Nano, RAM CPU dan GPU satu): `proses_gambar(..., batch_size=4)` bawaan; keluaran identik dengan 8 (enam gambar
`contoh/`, semua nilai sel sama), puncak 947 MB vs 1.404 MB, ±3% lebih lambat. `batch_size=2`: 718 MB, ±11% lebih lambat.

Dipakai dari kode lain:
```python
from inferensi import muat_model, proses_gambar
cp, ensemble, ambang_a = muat_model("bobot")
cells, anns = proses_gambar(rgb, cp, ensemble, ambang_a)   # rgb: array HxWx3 uint8
```
`cells`: per sel `F` (diameter px, diameter relatif), `skor` mask, `tepi`, `p_hipokrom`, `p_bentuk` (urutan `BENTUK`), `category_id` (17 kelas `CATEGORIES_17`; sel tepi = Unlabeled). `anns`: anotasi COCO berpoligon dengan `atribut`.

## TensorRT fp16 (lebih cepat)

Jaringan Cellpose sebagai engine TensorRT fp16: Orin Nano 25W **3,1 s per gambar** (PyTorch bfloat16 5,5 s), dan lebih
dekat ke fp32 daripada bfloat16 (kelas sama 99,8% vs 98,3%). Engine dibangun di perangkat (`bash trt/bangun_engine.sh`,
±3 menit) dan dipakai otomatis oleh `layanan.py`. Detail, hasil, dan kendala: [`trt/README.md`](trt/README.md).

## Dipakai aplikasi capture

`layanan.py` menjaga model tetap dimuat dan memproses satu gambar per permintaan (JSON per baris lewat stdin/stdout,
protokol di docstring-nya). Aplikasi menjalankannya dengan Python venv model bila `model_config.json` aplikasi berisi:
```json
{ "modelPath": "/home/jetson/rbc-model-jetson", "pythonPath": "/home/jetson/venv-model/bin/python" }
```
Model dimuat saat segmentasi pertama (±15 s), lalu ±5 s per gambar; proses keluar sendiri saat aplikasi berhenti.
Cache aktivasi GPU dilepas sesudah tiap gambar. Cek tanpa aplikasi:
```bash
echo '{"path": "/path/gambar.jpg"}' | python layanan.py 2>/dev/null
```

## Kesetaraan dengan kode riset

`inferensi.py` adalah salinan bagian inferensi `sardjito-atribut-eksperimen@8dc0123` (repo privat) supaya repo ini berdiri sendiri. Setiap fungsi dibandingkan teksnya dengan aslinya, dan keluarannya diuji identik (selisih 0, anotasi sama) pada tiga gambar contoh:
```bash
python cek_kesetaraan.py --kode ~/sardjito-atribut-eksperimen --gambar <folder gambar>   # butuh akses repo riset + scikit-learn, pycocotools
```
Kalau kode riset berubah, salin ulang fungsinya dan jalankan cek ini.

`cellpose_prune30.pth` berisi semua bobot Cellpose, jadi model dasar `cpsam` (±1,2 GB) **tidak** diunduh: `muat_model` membuat kerangka CPSAM dari berkas itu (pemuatan bawaan Cellpose dilewati), memangkas `prune_ffn(net, 0.3)`, lalu `load_state_dict` ketat dan bfloat16 seperti Cellpose. Diuji sama dengan cara lama (cpsam -> pangkas -> timpa): semua bobot identik, keluaran tiga gambar identik. Bergantung pada `cellpose==4.2.1.1`; versi lain, cek ulang.

Panduan setup Jetson lengkap: `docs/setup-jetson.md` di repo `image-acquisition-app`.
