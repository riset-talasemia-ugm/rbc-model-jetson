"""Inferensi model ringan tanpa repo riset: Cellpose-SAM prune30 -> crop sel -> Reinhard-FG -> ConvNeXt-atto
(warna, bentuk) -> diameter dari mask -> kelas 16 turunan.

Semua fungsi di bawah disalin apa adanya dari sardjito-atribut-eksperimen@8dc0123 (repo privat), kecuali
muat_model (baru, perakit), argumen batch_size di proses_gambar (asli: 8 tetap; keluaran identik), dan nilai
bawaan arsitektur di DuaKepala/muat yang ditulis langsung ("convnext_tiny", aslinya RESEP["arsitektur"]).
Sumber per bagian ditulis di atasnya. Kalau kode riset berubah, salin ulang dan jalankan perbandingan di README
(bagian "Kesetaraan dengan kode riset").

    from inferensi import muat_model, proses_gambar
    cp, ensemble, ambang_a = muat_model("bobot")
    cells, anns = proses_gambar(rgb, cp, ensemble, ambang_a)
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import find_objects

ROOT = Path(__file__).resolve().parent

# --- atribut/data.py ---
BENTUK = ["Ovalocyte", "Elliptocyte", "Target", "Schistocyte", "Burr", "Stomatocyte", "Teardrop", "Spherocyte", "Bite", "Blister"]

# --- atribut/klasifikator.py ---
UKURAN, MARGIN = 128, 0.1
_MEAN, _STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def _tensor(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((X.astype(np.float32) / 255 - _MEAN) / _STD).transpose(0, 3, 1, 2).astype(np.float32))


class DuaKepala(torch.nn.Module):
    def __init__(self, pralatih: bool = True, arsitektur: str = "convnext_tiny"):
        import timm

        super().__init__()
        self.backbone = timm.create_model(arsitektur, pretrained=pralatih, num_classes=0)
        self.backbone.eval()
        with torch.no_grad():
            f = int(self.backbone(torch.zeros(1, 3, UKURAN, UKURAN)).shape[-1])
        self.backbone.train()
        self.warna = torch.nn.Linear(f, 2)
        self.bentuk = torch.nn.Linear(f, len(BENTUK))

    def forward(self, x):
        h = self.backbone(x)
        return self.warna(h), self.bentuk(h)


def muat(path: Path, arsitektur: str = "convnext_tiny") -> DuaKepala:
    net = DuaKepala(pralatih=False, arsitektur=arsitektur)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def prediksi(net: DuaKepala, crops: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """-> p_hipokrom (N,), p_bentuk (N, len(BENTUK))."""
    dev = next(net.parameters()).device
    ph, pb = [np.zeros(0)], [np.zeros((0, len(BENTUK)))]
    with torch.inference_mode():
        for i in range(0, len(crops), batch):
            lw, lb = net(_tensor(crops[i:i + batch]).to(dev))
            ph.append(torch.softmax(lw.float(), 1)[:, 1].cpu().numpy())
            pb.append(torch.sigmoid(lb.float()).cpu().numpy())
    return np.concatenate(ph), np.concatenate(pb)


# --- atribut/kompresi_kd.py ---
FFN_NAMES = (("linear1", "linear2"), ("fc1", "fc2"), ("lin1", "lin2"))  # MLP ViT SAM (Cellpose cpsam)


def prune_ffn(module: torch.nn.Module, ratio: float = 0.3) -> float:
    """Pangkas pasangan Linear FFN (norma L1 per neuron) in-place; kembalikan fraksi neuron tersisa."""
    import torch.nn as nn

    total = kept = 0
    for _, owner in list(module.named_modules()):
        for a, b in FFN_NAMES:
            l1, l2 = getattr(owner, a, None), getattr(owner, b, None)
            if isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear):
                keep = max(1, round(l1.out_features * (1.0 - ratio)))
                imp = l1.weight.abs().sum(1) + l2.weight.abs().sum(0)
                idx = imp.topk(keep).indices.sort().values
                n1 = nn.Linear(l1.in_features, keep, bias=l1.bias is not None).to(l1.weight)
                n2 = nn.Linear(keep, l2.out_features, bias=l2.bias is not None).to(l2.weight)
                n1.weight.data.copy_(l1.weight.data[idx])
                n2.weight.data.copy_(l2.weight.data[:, idx])
                if l1.bias is not None:
                    n1.bias.data.copy_(l1.bias.data[idx])
                if l2.bias is not None:
                    n2.bias.data.copy_(l2.bias.data)
                setattr(owner, a, n1)
                setattr(owner, b, n2)
                total += l1.out_features
                kept += keep
    if not total:
        raise ValueError(f"tidak ada pasangan FFN {FFN_NAMES} di {type(module).__name__}")
    return kept / total


# --- atribut/ukuran.py ---
def diameter(luas: np.ndarray) -> np.ndarray:
    return 2 * np.sqrt(np.asarray(luas, float) / np.pi)


def fitur(luas: np.ndarray, kotak: np.ndarray, lebar: int, tinggi: int) -> np.ndarray:
    """luas (N,) piksel, kotak (N, 4) bbox [x, y, w, h] ketat -> (N, 2) [d_abs, d_rel_gambar]. Tanpa sel utuh: median semua."""
    d = diameter(luas)
    if not len(d):
        return np.zeros((0, 2))
    m = lebar / 410
    x, y, w, h = np.asarray(kotak, float).reshape(-1, 4).T
    utuh = ~((x < m) | (y < m) | (x + w - 1 >= lebar - m) | (y + h - 1 >= tinggi - m))
    return np.c_[d, d / np.median(d[utuh] if utuh.any() else d)]


# --- atribut/turunan.py (CLASS_NAMES, resolve_class dari tambahan-dataset skrip/overlay_jenis_sel.py@073b2cc) ---
CLASS_NAMES = {
    0: "Normal", 1: "Macrocyte", 2: "Microcyte", 3: "Spherocyte", 4: "Target",
    5: "Stomatocyte", 6: "Ovalocyte", 7: "Teardrop", 8: "Burr", 9: "Schistocyte",
    10: "Uncategorised", 11: "Hypochromia", 12: "Elliptocyte",
    13: "Bite", 14: "Blister", 15: "Microcytic Hypochromia",
}
_ID = {v: k for k, v in CLASS_NAMES.items()}


def resolve_class(hypo, shape, size, overlap):
    """Aturan kelas (single label): hipokrom hanya menang atas ovalosit/ellips/normal, karena bentuk itu masih
    terbaca dari rasio sumbu mask. Bentuk lain (target, stomatosit, teardrop, burr, skistosit, bite, blister,
    sferosit) menang atas hipokrom. Lalu hipokrom+mikrosit -> 15; hipokrom -> 11; bentuk > ukuran > bertumpuk > normal."""
    if hypo:
        keep = [s for s in shape if s not in (6, 12, 10)]  # 10 = teks tak dikenal: hipokrom tetap menang
        return keep[0] if keep else 15 if 2 in size else 11
    return shape[0] if shape else size[0] if size else 10 if overlap else 0


def kelas_16(mikro: bool, hipokrom: bool, bentuk: list[str]) -> str:
    """bentuk = nama kelompok (BENTUK), urutan = prioritas (prediksi: probabilitas menurun). Makrosit tidak diprediksi."""
    return CLASS_NAMES[resolve_class(bool(hipokrom), [_ID[b] for b in bentuk], [2] if mikro else [], False)]


# --- atribut/prediktor.py ---
def skala_cellpose(lebar: int) -> float:
    """Sel ~63 px untuk Cellpose: Sardjito (4100 px) dikecilkan 0,25 seperti pra-anotasi; v8 (640 px) apa adanya."""
    return 0.25 if lebar > 2000 else 1.0


def skor_mask(lab: np.ndarray, cellprob: np.ndarray) -> np.ndarray:
    """Rata-rata sigmoid(cellprob) tiap label (urut id seperti masks_dari_label), dihitung pada skala Cellpose."""
    ids = np.unique(lab)
    ids = ids[ids != 0]
    if not len(ids):
        return np.zeros(0)
    p = 1 / (1 + np.exp(-cellprob.astype(np.float64)))
    jumlah = np.bincount(lab.ravel(), weights=p.ravel(), minlength=ids.max() + 1)
    n = np.bincount(lab.ravel(), minlength=ids.max() + 1)
    return jumlah[ids] / n[ids]


# --- atribut/validasi_eksternal.py ---
def _lab_stat(lab: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    pix = lab[mask] if mask is not None else lab.reshape(-1, 3)
    return pix.mean(axis=0).astype(np.float64), np.maximum(pix.std(axis=0).astype(np.float64), 1e-6)


CATEGORIES_17 = [
    {"id": 0, "name": "Normal", "supercategory": "RBC"},
    {"id": 1, "name": "Macrocyte", "supercategory": "RBC"},
    {"id": 2, "name": "Microcyte", "supercategory": "RBC"},
    {"id": 3, "name": "Spherocyte", "supercategory": "RBC"},
    {"id": 4, "name": "Target", "supercategory": "RBC"},
    {"id": 5, "name": "Stomatocyte", "supercategory": "RBC"},
    {"id": 6, "name": "Ovalocyte", "supercategory": "RBC"},
    {"id": 7, "name": "Teardrop", "supercategory": "RBC"},
    {"id": 8, "name": "Burr", "supercategory": "RBC"},
    {"id": 9, "name": "Schistocyte", "supercategory": "RBC"},
    {"id": 10, "name": "Uncategorised", "supercategory": "RBC"},
    {"id": 11, "name": "Hypochromia", "supercategory": "RBC"},
    {"id": 12, "name": "Elliptocyte", "supercategory": "RBC"},
    {"id": 13, "name": "Bite", "supercategory": "RBC"},
    {"id": 14, "name": "Blister", "supercategory": "RBC"},
    {"id": 15, "name": "Microcytic Hypochromia", "supercategory": "RBC"},
    {"id": 16, "name": "Unlabeled", "supercategory": "RBC"},
]
CAT_NAME_TO_ID = {c["name"]: c["id"] for c in CATEGORIES_17}


def _is_tepi(bbox: np.ndarray, W: int, H: int, margin: int = 2) -> np.ndarray:
    x, y, w, h = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]
    return (x <= margin) | (y <= margin) | (x + w >= W - margin) | (y + h >= H - margin)


def _crop_bbox(rgb: np.ndarray, bboxes: np.ndarray, margin: float = MARGIN, ukuran: int = UKURAN) -> np.ndarray:
    H, W = rgb.shape[:2]
    crops = np.empty((len(bboxes), ukuran, ukuran, 3), np.uint8)
    for i, (x0, y0, bw, bh) in enumerate(bboxes):
        x0, y0, x1, y1 = int(x0), int(y0), int(x0 + bw), int(y0 + bh)
        my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
        c = rgb[max(0, y0 - my):min(H, y1 + my), max(0, x0 - mx):min(W, x1 + mx)]
        crops[i] = cv2.resize(c, (ukuran, ukuran), interpolation=cv2.INTER_AREA)
    return crops


def _reinhard_crops_lab(crops_lab: np.ndarray, src_mean: np.ndarray, src_std: np.ndarray,
                        tgt_mean: np.ndarray, tgt_std: np.ndarray) -> np.ndarray:
    """Terapkan transformasi linear Reinhard LAB langsung pada batch crop (N, 128, 128, 3)."""
    out = np.empty_like(crops_lab, dtype=np.uint8)
    scale = tgt_std / np.maximum(src_std, 1e-6)
    for i in range(len(crops_lab)):
        lab = (crops_lab[i] - src_mean) * scale + tgt_mean
        lab_u8 = np.clip(lab, 0, 255).astype(np.uint8)
        out[i] = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)
    return out


def _ekstrak_poligon(lab: np.ndarray, sl, cid: int, sx: float, sy: float) -> list[list[float]]:
    """Ekstrak poligon COCO skala penuh dari potongan label Cellpose."""
    sub = (lab[sl] == cid).astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    cnt = max(cnts, key=cv2.contourArea)
    eps = 0.008 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 3:
        approx = cnt
    if len(approx) < 3:
        return []
    y_off, x_off = sl[0].start, sl[1].start
    pts = approx.reshape(-1, 2)
    poly = []
    for px, py in pts:
        poly.append(round((float(px) + x_off) * sx, 1))
        poly.append(round((float(py) + y_off) * sy, 1))
    return [poly]


def proses_gambar(rgb: np.ndarray, cp, ensemble: list[dict], ambang_a: float,
                  ambang_skor: float = 0.5, batch_size: int = 4) -> tuple[list[dict], list[dict]]:
    """-> (cells_meta, coco_anns_tanpa_id) untuk satu gambar.

    batch_size = jumlah tile Cellpose sekaligus. 4 (Orin Nano 25W): memori GPU puncak 947 MB vs 1404 MB pada 8,
    ±3% lebih lambat, jumlah sel sama. Kode riset memakai 8."""
    H, W = rgb.shape[:2]
    s = skala_cellpose(W)
    kecil = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else rgb
    lab, flows = cp.eval(kecil, batch_size=batch_size)[:2]
    ids = np.unique(lab)
    ids = ids[ids != 0]
    if not len(ids):
        return [], []

    skors = skor_mask(lab, flows[2])
    keep = skors >= ambang_skor
    ids = ids[keep]
    skors = skors[keep]
    if not len(ids):
        return [], []

    h_s, w_s = lab.shape[:2]
    sx, sy = W / w_s, H / h_s
    area_s = np.bincount(lab.ravel(), minlength=int(ids.max()) + 1)[ids].astype(np.float64)
    areas = area_s * (sx * sy)

    objs = find_objects(lab)
    bboxes = np.empty((len(ids), 4), np.float64)
    polys = []
    for idx_i, cid in enumerate(ids):
        sl = objs[int(cid) - 1]
        y0, y1 = sl[0].start * sy, sl[0].stop * sy
        x0, x1 = sl[1].start * sx, sl[1].stop * sx
        bboxes[idx_i] = [round(x0, 1), round(y0, 1), round(max(1.0, x1 - x0), 1), round(max(1.0, y1 - y0), 1)]
        polys.append(_ekstrak_poligon(lab, sl, int(cid), sx, sy))

    F = fitur(areas, bboxes, W, H)
    tepi = _is_tepi(bboxes, W, H)

    # Statistik LAB foreground & penuh dihitung sekali di skala kecil (16x lebih cepat, identik)
    keep_lut = np.zeros(int(lab.max()) + 1, np.uint8)
    keep_lut[ids] = 1
    fg_small = keep_lut[lab] > 0
    kecil_lab = cv2.cvtColor(kecil, cv2.COLOR_RGB2LAB).astype(np.float64)
    src_fg_mean, src_fg_std = _lab_stat(kecil_lab, fg_small) if fg_small.any() else _lab_stat(kecil_lab)
    src_all_mean, src_all_std = _lab_stat(kecil_lab)

    # Crop mentah & konversi LAB sekali saja untuk seluruh ensemble
    crops_raw = _crop_bbox(rgb, bboxes)
    crops_lab = np.array([cv2.cvtColor(c, cv2.COLOR_RGB2LAB) for c in crops_raw], dtype=np.float64)

    ph_sum = np.zeros(len(ids), np.float64)
    pb_sum = np.zeros((len(ids), len(BENTUK)), np.float64)
    for item in ensemble:
        if item["reinhard_target"] is not None:
            tgt_m, tgt_s = item["reinhard_target"]
            if item["reinhard_fg"]:
                crops_in = _reinhard_crops_lab(crops_lab, src_fg_mean, src_fg_std, tgt_m, tgt_s)
            else:
                crops_in = _reinhard_crops_lab(crops_lab, src_all_mean, src_all_std, tgt_m, tgt_s)
        else:
            crops_in = crops_raw
        ph, pb = prediksi(item["net"], crops_in)
        ph_sum += ph
        pb_sum += pb

    ph_avg = ph_sum / len(ensemble)
    pb_avg = pb_sum / len(ensemble)

    cells, anns = [], []
    for i in range(len(ids)):
        diam = float(F[i, 0])
        is_t = bool(tepi[i])
        ph_i = float(ph_avg[i])
        pb_i = [float(v) for v in pb_avg[i]]
        if is_t:
            cat_id = CAT_NAME_TO_ID["Unlabeled"]
        else:
            urut = [BENTUK[j] for j in np.argsort(-pb_avg[i]) if pb_avg[i, j] >= 0.5]
            k_name = kelas_16(diam < ambang_a, ph_i >= 0.5, urut)
            cat_id = CAT_NAME_TO_ID[k_name]
        cells.append({
            "F": [diam, float(F[i, 1])],
            "skor": float(skors[i]),
            "tepi": is_t,
            "p_hipokrom": ph_i,
            "p_bentuk": pb_i,
            "category_id": cat_id,
        })
        if polys[i]:
            anns.append({
                "iscrowd": 0,
                "category_id": cat_id,
                "segmentation": polys[i],
                "area": round(float(areas[i]), 1),
                "bbox": [float(v) for v in bboxes[i]],
                "atribut": {
                    "diameter_px": round(diam, 2),
                    "p_hipokrom": round(ph_i, 4),
                    "p_bentuk": [round(v, 4) for v in pb_i],
                    "tepi": is_t,
                    "skor": round(float(skors[i]), 4),
                },
            })
    return cells, anns


# --- baru: perakit ---
def muat_model(bobot: Path | str = ROOT / "bobot", jaringan_cellpose: bool = True):
    """-> (cellpose prune30, ensemble satu model ConvNeXt-atto, ambang diameter mikrosit dalam px).

    jaringan_cellpose=False: kerangka CellposeModel dibangun di CPU tanpa bobot dan cp.net = None, device tetap GPU;
    pemanggil mengisi cp.net (engine TensorRT, trt/trt_cellpose.py). Jaringan PyTorch ±1,3 GB tidak pernah ke GPU:
    di Orin Nano 8 GB, membangunnya di GPU lalu menggantinya kehabisan memori bila aplikasi dan browser berjalan."""
    from cellpose import models, vit

    bobot = Path(bobot)
    p_cp = bobot / "cellpose_prune30.pth"
    if not jaringan_cellpose:
        # CellposeModel.__init__ membangun CPSAM (ViT-L, ±300 juta parameter acak, ±4 s di Orin Nano) lalu memuat bobot;
        # di sini keduanya diganti modul kosong karena cp.net diisi engine. Sama ponytail-nya: cellpose 4.2.1.1.
        class _Kosong(torch.nn.Module):
            def __init__(self, *a, **k):
                super().__init__()

            def load_model(self, *a, **k):
                pass

        asli = models.CPSAM
        models.CPSAM = _Kosong
        try:
            cp = models.CellposeModel(device=torch.device("cpu"), pretrained_model=str(p_cp))
        finally:
            models.CPSAM = asli
        cp.net = None
        gc.collect()
        if torch.cuda.is_available():  # tiling dan flow -> mask tetap di GPU, seperti gpu=True
            cp.device, cp.gpu = torch.device("cuda"), True
        return (cp,) + _muat_klasifikator(bobot)

    # Kerangka CPSAM tanpa mengunduh cpsam (±1,2 GB): file ada di disk, jadi Cellpose tidak mengunduh; pemuatan
    # bawaannya (strict=False, bentuk belum dipangkas) dilewati karena semua bobot dimuat penuh di bawah.
    # ponytail: bergantung pada isi CellposeModel.__init__ cellpose 4.2.1.1; versi lain, cek ulang dengan cek_kesetaraan.py
    asli = vit.BaseModel.load_model
    vit.BaseModel.load_model = lambda self, *a, **k: None
    try:
        cp = models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=str(p_cp))
    finally:
        vit.BaseModel.load_model = asli
    prune_ffn(cp.net, 0.3)  # bentuk lapisan hanya bergantung pada rasio
    cp.net.load_state_dict(torch.load(p_cp, map_location="cpu", weights_only=False))  # strict: semua kunci terisi
    cp.net.to(cp.net.dtype)  # seperti akhir load_model Cellpose (bfloat16 bawaan)
    # Lepas blok cache allocator yang kosong sesudah fp32 -> bfloat16 (Orin Nano: reserved 950 -> 830 MB). Di Jetson
    # RAM CPU dan GPU satu. Sisa ±350 MB dari kerangka fp32 Cellpose (dibangun di GPU) tidak bisa dilepas dari sini.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (cp,) + _muat_klasifikator(bobot)


def _muat_klasifikator(bobot: Path):
    net = muat(bobot / "convnext_atto_nokd.pth", "convnext_atto")
    rein = json.loads((ROOT / "reinhard.json").read_text(encoding="utf-8"))
    ambang_a = float(json.loads((ROOT / "ukuran.json").read_text(encoding="utf-8"))["model"]["A"]["ambang"])
    ensemble = [{"fold": 0, "net": net, "reinhard_fg": bool(rein.get("fg", False)),
                 "reinhard_target": (np.array(rein["mean"], np.float64), np.array(rein["std"], np.float64))}]
    return ensemble, ambang_a
