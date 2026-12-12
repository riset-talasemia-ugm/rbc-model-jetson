# rbc-model-jetson

Model ringan morfologi eritrosit (riset talasemia) untuk diuji di NVIDIA Jetson Orin Nano.
Model masih tahap riset: **bukan alat diagnosis**, hasilnya belum divalidasi untuk keputusan klinis.

Alur: **Cellpose-SAM dipangkas 30%** (segmentasi sel) → crop sel → normalisasi warna Reinhard (statistik piksel sel) → **ConvNeXt-atto** (warna: hipokrom/normokrom; bentuk: 10 kelompok multi-label) → ukuran dari luas mask → kelas turunan.

Sumber: run 28 pasien `sardjito-atribut-eksperimen@8dc0123`, fold 0 (`kompresi_kd_reinhard_fg/20261211-8dc0123`).

## Berkas

Bobot ada di [Release `v0.1.0-8dc0123`](../../releases/tag/v0.1.0-8dc0123) (Cellpose > 100 MB, tidak bisa disimpan di git):

```bash
bash unduh.sh          # ke bobot/, cek SHA256SUMS
```

| Berkas | Isi | Ukuran |
|---|---|---|
| `cellpose_prune30.pth` | `state_dict` Cellpose-SAM sesudah FFN dipangkas 30% + fine-tune | 977 MB |
| `convnext_atto_nokd.pth` | klasifikator atribut ConvNeXt-atto (dua kepala: warna, bentuk) | 14 MB |

Di repo: `reinhard.json` (target warna LAB, `fg: true`), `ukuran.json` (ambang diameter mikrosit), `ringkasan_kompresi_kd.csv` (semua varian kompresi), `SHA256SUMS`, `uji_model.py`.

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

Butuh PyTorch NVIDIA untuk JetPack, `cellpose==4.2.1.1`, `timm==1.0.31`, `opencv-python-headless`, `scipy`, `scikit-learn`, `pycocotools`, dan kode riset (repo privat):

```bash
git clone https://github.com/riset-talasemia-ugm/sardjito-atribut-eksperimen.git ~/sardjito-atribut-eksperimen
git -C ~/sardjito-atribut-eksperimen checkout 8dc0123
export CELLPOSE_LOCAL_MODELS_PATH=~/model/cellpose     # model dasar cpsam (±1,2 GB) diunduh ke sini saat pertama
python uji_model.py --kode ~/sardjito-atribut-eksperimen --gambar ~/thalassemia-capture-app/contoh
```

Keluaran: detik per gambar (gambar pertama = pemanasan), jumlah sel dan sel hipokrom per gambar, memori GPU puncak.

`cellpose_prune30.pth` dimuat dengan: `CellposeModel()` (cpsam) → `prune_ffn(net, 0.3)` → `load_state_dict`. Bentuk lapisan sesudah pemangkasan hanya bergantung pada rasio, jadi semua bobot tertimpa.

Panduan setup Jetson lengkap: `docs/setup-jetson.md` di repo `image-acquisition-app`.
