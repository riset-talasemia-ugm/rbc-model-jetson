# yolo_2stage: YOLO26n-seg + mobilenetv3_small (dua tahap)

Alternatif ringan untuk pipeline Cellpose di folder atas. Model masih tahap riset: **bukan alat diagnosis**.

Alur: **YOLO26n-seg 1 kelas** (`2S-D1`, mask sel) → crop sel 448 px dengan latar median → **mobilenetv3_small dua kepala**
(`2S-SM1-NoSiam`: warna hipokrom/normokrom, 10 bentuk multi-label) → ukuran dari diameter mask (mikrosit bila
< 260,92 px) → kelas 16 turunan. Skor sel = p_deteksi × p_kelas; sel dengan skor < 0,5 dibuang (sama dengan evaluasi).

Sumber: pipeline `chula_sarjito`, run `full_sardjito_08-12-2026` fold 0 (HF `Mwinner/newsarjito`).

## Berkas

| Berkas | Isi | Ukuran |
|---|---|---|
| `weights/2S-D1.pt` | detektor YOLO26n-seg 1 kelas, imgsz 640 (berkas asli dari HF) | 6,6 MB |
| `weights/2S-SM1-NoSiam.pth` | `state_dict` klasifikator (dari `best.pt` asli, bobot identik) | 5,3 MB |
| `config.json` | ambang, arsitektur, SHA256 berkas asli | |
| `inferensi_yolo.py` | kode inferensi berdiri sendiri + uji kecepatan | |

Bobot cukup kecil untuk disimpan di git, jadi tidak perlu `unduh.sh`.

## Mengapa model ini

Data uji fold 0 Sardjito (4 pasien, RTX 5090). Dari semua klasifikator dua tahap, `2S-SM1-NoSiam` punya skor gabungan
atribut tertinggi:

| Pipeline | Warna F1 | Bentuk F1 makro | Kappa ukuran A | ICSH grade acc / kappa | mAP50 (16 kelas) |
|---|---|---|---|---|---|
| **2S-D1 + 2S-SM1-NoSiam (ini)** | 0,606 | **0,462** | 0,491 | **0,800 / 0,599** | 0,294 |
| 2S-D1 + 2S-M7 | 0,598 | 0,433 | 0,482 | 0,750 / 0,563 | **0,336** |
| 2S-D1 + 2S-SE1 (efficientnet_b0) | **0,613** | 0,423 | 0,490 | 0,717 / 0,501 | 0,309 |

Detektor 2S-D1 sendiri: mask mAP50 0,990, mAP50-95 0,837.
Satu fold, 4 pasien uji: selisih kecil antarmodel belum tentu nyata. Angka ini **tidak bisa dibandingkan langsung**
dengan tabel Cellpose + ConvNeXt di README atas (data uji, metrik dan run berbeda).

## Uji di Jetson

Butuh PyTorch NVIDIA untuk JetPack, `ultralytics==8.4.225` (versi saat training), `timm>=1.0.30`, `opencv-python-headless`.
Tidak butuh repo riset, `pycocotools`, atau `scikit-learn`.

**Versi ultralytics harus 8.4.225.** Dengan 8.4.41, dua gambar uji memberi 132 dan 120 sel (8.4.225: 126 dan 121), dan
sebaran kelasnya ikut bergeser (Microcyte 52 vs 65).

```bash
cd yolo_2stage
python inferensi_yolo.py --gambar ~/thalassemia-capture-app/contoh
python inferensi_yolo.py --gambar ~/thalassemia-capture-app/contoh --cepat   # ±2x lebih cepat, tidak identik
```

Keluaran: detik per gambar (gambar pertama = pemanasan), jumlah sel dan sel hipokrom per gambar, jumlah per kelas,
memori GPU puncak. `--keluar hasil.json` menyimpan semua sel.

### Lebih cepat dengan TensorRT FP16 (opsional)

Engine harus dibuat **di Jetson itu sendiri** (terikat GPU dan versi TensorRT):

```bash
yolo export model=weights/2S-D1.pt format=engine half=True imgsz=640 device=0
python inferensi_yolo.py --gambar <folder> --det weights/2S-D1.engine
```

Klasifikator tetap PyTorch FP32 (1,3 juta parameter, bukan bagian yang lambat). 2S-D1 belum pernah diuji dalam FP16;
YOLO26n-seg sejenis di run ini (1S-11) hanya turun 0,003 mask mAP50 dalam FP16, tetapi jumlah sel dan kelas sebaiknya
dicek ulang setelah memakai engine. **Jangan pakai INT8** untuk klasifikator: semua varian INT8 di run ini gagal uji
(F1 bentuk anjlok).

## Dipakai dari kode lain

```python
from inferensi_yolo import muat_model, proses_gambar
model = muat_model()                 # atau muat_model("weights/2S-D1.engine")
sel = proses_gambar(rgb, model)      # rgb: array HxWx3 uint8 (RGB); conf_det=0.5 untuk mode cepat
```

Satu dict per sel: `bbox` [x, y, w, h] px, `skor`, `p_det`, `kelas` (nama kelas 16), `diameter_px`, `diameter_rel`,
`mikrosit`, `p_hipokrom`, `hipokrom`, `bentuk` (bentuk ≥ 0,5, urut probabilitas), `p_bentuk`, `tepi` (sel menyentuh tepi
gambar, margin lebar/410).

Beda dengan `inferensi.py` (Cellpose): keluarannya bukan anotasi COCO berpoligon dan belum disambungkan ke `layanan.py`,
jadi aplikasi capture masih memakai pipeline Cellpose.

## Kesetaraan dengan pipeline riset

Fungsi-fungsinya disalin dari `sarjito_pipeline` (`predictors.DuaTahapPredictor`, `prep_dataset.crop_sel`,
`tim/atribut/ukuran.py`, `tim/atribut/turunan.py`, `models_cls.SiameseMultiHeadRBCNet`). Satu perubahan: pipeline
menyimpan semua mask resolusi penuh sekaligus (300 × 4100 × 3075 = 3,5 GB, tidak muat di Orin), di sini satu per satu
lalu dipotong ke bbox-nya.

Diuji pada 6 gambar mentah Sardjito (A33_10, C167_1, D290_1, F678_10, K1065_10, O2271_3; 700 sel), dibandingkan dengan
`DuaTahapPredictor` pipeline memakai bobot `best.pt` asli:

| Mode | Sel & kelas | Selisih maks skor / p_hipokrom / p_bentuk | Diameter | Waktu (laptop RTX 3050) |
|---|---|---|---|---|
| bawaan (`conf_det=0.0`, sama dengan evaluasi) | identik 700/700 | ≤ 1,2e-7 | identik | ±11–13 s/gambar |
| `--cepat` (`conf_det=0.5`) | 4 gambar identik; 2 gambar +1 dan +3 sel | ≤ 0,036 | identik | ±4–6 s/gambar |

Dengan `--cepat`, deteksi berskor < 0,5 tidak diproses. Deteksi itu tidak pernah jadi sel, tetapi ikut menentukan warna
latar crop, jadi probabilitas sedikit bergeser dan sel di dekat ambang 0,5 bisa masuk atau keluar. Untuk angka yang
setara dengan tabel di atas, pakai mode bawaan.

Skrip perbandingan butuh repo riset dan tidak disertakan di sini.

## Catatan

- **Ambang ukuran direkonstruksi.** `ukuran_model.json` run ini tidak ikut diunggah ke HF. Ambang 260,9168 px adalah titik
  tengah rentang (260,8948; 260,9388] yang cocok dengan semua 85.683 keputusan mikrosit di `atribut_metrics.json` run itu.
- **Ukuran hanya berlaku untuk gambar seperti data Sardjito** (4100 × 3075, perbesaran sama). Kamera atau resolusi lain
  menggeser diameter piksel, jadi kelas mikrosit/Microcytic Hypochromia salah walau deteksi dan bentuk masih jalan.
- Belum diukur di Jetson.
