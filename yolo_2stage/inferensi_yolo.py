"""Inferensi 2 tahap tanpa repo riset: YOLO26n-seg 1 kelas (2S-D1) -> crop sel 448 -> mobilenetv3_small dua kepala
(2S-SM1-NoSiam: warna + 10 bentuk) -> diameter dari mask (ukuran varian A) -> kelas 16 turunan.

Logika disalin dari pipeline chula_sarjito (sarjito_pipeline/predictors.py DuaTahapPredictor, prep_dataset.crop_sel,
tim/atribut/ukuran.py, tim/atribut/turunan.py, models_cls.py). Bedanya hanya cara memegang mask: pipeline menyimpan
semua mask resolusi penuh sekaligus (±12 MB per sel pada 4100x3075), di sini satu per satu lalu dipotong ke bbox-nya,
supaya muat di memori Orin Nano. Keluarannya diuji sama dengan pipeline (README.md).

    python inferensi_yolo.py --gambar folder_gambar            # waktu per gambar + ringkasan kelas
    python inferensi_yolo.py --gambar folder --det weights/2S-D1.engine --keluar hasil.json
    python inferensi_yolo.py --gambar folder --cepat             # deteksi conf 0.5, tidak identik

    from inferensi_yolo import muat_model, proses_gambar
    model = muat_model()
    sel = proses_gambar(rgb, model)   # rgb: array HxWx3 uint8
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

# urutan kepala bentuk klasifikator (tim/atribut/data.py)
BENTUK = ["Ovalocyte", "Elliptocyte", "Target", "Schistocyte", "Burr", "Stomatocyte", "Teardrop", "Spherocyte", "Bite", "Blister"]
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EPS = 1e-6


# --- models_cls.py: hanya bagian forward SiameseMultiHeadRBCNet (nama atribut sama supaya state_dict cocok) ---
class CosineHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.scale = float(scale)

    def forward(self, z):
        return self.scale * (z @ F.normalize(self.weight, p=2, dim=1, eps=EPS).t()) + self.bias


class SiameseMultiHeadRBCNet(nn.Module):
    def __init__(self, backbone: str, emb_dim: int = 128):
        import timm

        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, features_only=True)
        c = self.backbone.feature_info.channels()[-1]

        def proj():
            return nn.Sequential(nn.Linear(c, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, emb_dim))

        self.drop = nn.Dropout(0.2)
        self.proj_warna, self.proj_bentuk = proj(), proj()
        self.head_warna, self.head_bentuk = CosineHead(emb_dim, 2), CosineHead(emb_dim, 10)

    def forward(self, x):
        z = self.drop(self.backbone(x)[-1].mean((2, 3)))
        zw = F.normalize(self.proj_warna(z), p=2, dim=-1, eps=EPS)
        zb = F.normalize(self.proj_bentuk(z), p=2, dim=-1, eps=EPS)
        return self.head_warna(zw), self.head_bentuk(zb)


# --- tim/atribut/turunan.py ---
CLASS_NAMES = {
    0: "Normal", 1: "Macrocyte", 2: "Microcyte", 3: "Spherocyte", 4: "Target",
    5: "Stomatocyte", 6: "Ovalocyte", 7: "Teardrop", 8: "Burr", 9: "Schistocyte",
    10: "Uncategorised", 11: "Hypochromia", 12: "Elliptocyte",
    13: "Bite", 14: "Blister", 15: "Microcytic Hypochromia",
}
_ID = {v: k for k, v in CLASS_NAMES.items()}


def resolve_class(hypo, shape, size, overlap):
    if hypo:
        keep = [s for s in shape if s not in (6, 12, 10)]
        return keep[0] if keep else 15 if 2 in size else 11
    return shape[0] if shape else size[0] if size else 10 if overlap else 0


def kelas_16(mikro: bool, hipokrom: bool, bentuk: list[str]) -> str:
    return CLASS_NAMES[resolve_class(bool(hipokrom), [_ID[b] for b in bentuk], [2] if mikro else [], False)]


# --- predictors.skor_dua_tahap ---
def skor_dua_tahap(p_det: float, kelas: str, p_bentuk: dict, p_hipokrom: float) -> float:
    if kelas in BENTUK:
        return p_det * float(p_bentuk[kelas])
    if kelas in ("Hypochromia", "Microcytic Hypochromia"):
        return p_det * float(p_hipokrom)
    return p_det * (1.0 - float(p_hipokrom))


def _potong_letterbox(mh: int, mw: int, H: int, W: int) -> tuple[int, int, int, int]:
    """predictors.masks_to_fullres: buang padding letterbox dari mask resolusi input."""
    gain = min(mh / H, mw / W)
    pw, ph = (mw - round(W * gain)) / 2, (mh - round(H * gain)) / 2
    return round(ph - 0.1), mh - round(ph + 0.1), round(pw - 0.1), mw - round(pw + 0.1)


def _mask_per_sel(masks_low: np.ndarray, H: int, W: int):
    """-> daftar (x0, y0, mask bbox bool) per sel, luas (N,), union mask di grid ::8 (untuk warna latar).
    Satu mask resolusi penuh pada satu waktu; isinya identik dengan masks_to_fullres pipeline."""
    top, bottom, left, right = _potong_letterbox(*masks_low.shape[1:], H, W)
    potong, luas = [], np.zeros(len(masks_low))
    union8 = np.zeros(((H + 7) // 8, (W + 7) // 8), bool)
    for k, m in enumerate(masks_low):
        full = cv2.resize(np.ascontiguousarray(m[top:bottom, left:right]), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        union8 |= full[::8, ::8]
        kol = np.flatnonzero(full.any(0))
        if not len(kol):
            potong.append(None)
            continue
        bar = np.flatnonzero(full[:, kol[0]:kol[-1] + 1].any(1))
        y0, y1, x0, x1 = bar[0], bar[-1], kol[0], kol[-1]
        sub = full[y0:y1 + 1, x0:x1 + 1].copy()
        luas[k] = sub.sum()
        potong.append((int(x0), int(y0), sub))
    return potong, luas, union8


def _crop_sel(rgb: np.ndarray, sel, bg: np.ndarray, d: int, crop: int = 448, out: int = 224) -> np.ndarray:
    """prep_dataset.crop_sel mode fixed448 dengan mask yang disimpan sebagai potongan bbox."""
    if sel is None:
        return np.full((out, out, 3), bg, np.uint8)
    h, w = rgb.shape[:2]
    bx0, by0, sub = sel
    bx1, by1 = bx0 + sub.shape[1] - 1, by0 + sub.shape[0] - 1
    side = max(by1 - by0 + 1, bx1 - bx0 + 1)
    s = int(np.ceil(side * 1.1)) if side > crop else crop
    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    X1, Y1 = cx - s // 2, cy - s // 2
    sx1, sy1, sx2, sy2 = max(0, X1), max(0, Y1), min(w, X1 + s), min(h, Y1 + s)
    canvas = np.empty((s, s, 3), np.uint8)
    canvas[:] = bg
    m = np.zeros((sy2 - sy1, sx2 - sx1), np.uint8)  # = mask[sy1:sy2, sx1:sx2] pipeline
    ix0, iy0, ix1, iy1 = max(bx0, sx1), max(by0, sy1), min(bx1 + 1, sx2), min(by1 + 1, sy2)
    if ix1 > ix0 and iy1 > iy0:
        m[iy0 - sy1:iy1 - sy1, ix0 - sx1:ix1 - sx1] = sub[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    if d > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    keep = m > 0
    patch = canvas[sy1 - Y1:sy2 - Y1, sx1 - X1:sx2 - X1]
    patch[keep] = rgb[sy1:sy2, sx1:sx2][keep]
    return cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA if s >= out else cv2.INTER_LINEAR)


def muat_model(det: Path | str | None = None, device: str | None = None) -> dict:
    """det: .pt (bawaan), atau .engine/.onnx hasil ekspor Ultralytics dari 2S-D1.pt."""
    from ultralytics import YOLO

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    k = CFG["klasifikator"]
    cls = SiameseMultiHeadRBCNet(k["backbone"], k["emb_dim"])
    cls.load_state_dict(torch.load(ROOT / k["berkas"], map_location="cpu", weights_only=True))
    return {"det": YOLO(str(det or ROOT / CFG["detektor"]["berkas"]), task="segment"),
            "cls": cls.to(dev).eval(), "dev": dev}


@torch.no_grad()
def proses_gambar(rgb: np.ndarray, model: dict, conf_det: float = 0.0, batch: int = 256) -> list[dict]:
    """rgb HxWx3 uint8 -> satu dict per sel berskor >= ambang_skor (skor = p_det * p_kelas, seperti evaluasi).
    conf_det 0.0 = evaluasi pipeline (keluaran identik). Mask berskor rendah tidak pernah jadi sel, tetapi ikut
    menentukan warna latar crop; conf_det = ambang_skor (0.5) ±2x lebih cepat dengan selisih kecil (README.md).
    batch 256 seperti pipeline: ukuran batch lain menggeser probabilitas ±1e-3 di GPU (pemilihan algoritma cuDNN)."""
    H, W = rgb.shape[:2]
    amb = CFG["ambang_skor"]
    r = model["det"].predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=CFG["detektor"]["imgsz"], conf=conf_det, iou=0.7,
                             max_det=300, retina_masks=False, verbose=False, device=str(model["dev"]))[0]
    if r.masks is None or len(r.boxes) == 0:
        return []
    p_det = r.boxes.conf.float().cpu().numpy()
    potong, luas, union8 = _mask_per_sel(r.masks.data.float().cpu().numpy(), H, W)

    bg_px = rgb[::8, ::8][~union8]
    bg = np.median(bg_px, axis=0).astype(np.uint8) if len(bg_px) else np.array([220, 220, 220], np.uint8)
    d = round(W / 205)
    crops = np.stack([_crop_sel(rgb, s, bg, d) for s in potong])

    # ukuran.fitur: diameter ekuivalen luas, relatif terhadap median sel utuh (tidak menyentuh tepi)
    kotak = np.array([(s[0], s[1], s[2].shape[1], s[2].shape[0]) if s else (0, 0, 0, 0) for s in potong], float)
    diam = 2 * np.sqrt(luas / np.pi)
    mt = W / 410
    x, y, w, h = kotak.T
    utuh = ~((x < mt) | (y < mt) | (x + w - 1 >= W - mt) | (y + h - 1 >= H - mt))
    d_rel = diam / np.median(diam[utuh] if utuh.any() else diam)
    mikro = diam < CFG["ukuran"]["ambang_diameter_px"]

    ph, pb = [], []
    for i in range(0, len(crops), batch):
        u8 = torch.from_numpy(crops[i:i + batch]).permute(0, 3, 1, 2).to(model["dev"])
        lw, lb = model["cls"]((u8.float() / 255 - _MEAN.to(u8.device)) / _STD.to(u8.device))
        ph.append(torch.softmax(lw.float(), 1)[:, 1].cpu().numpy())
        pb.append(torch.sigmoid(lb.float()).cpu().numpy())
    ph, pb = np.concatenate(ph), np.concatenate(pb)

    sel = []
    for k in range(len(potong)):
        urut = [BENTUK[j] for j in np.argsort(-pb[k]) if pb[k, j] >= CFG["ambang_bentuk"]]
        hipo = bool(ph[k] >= CFG["ambang_hipokrom"])
        nama = kelas_16(bool(mikro[k]), hipo, urut)
        skor = skor_dua_tahap(float(p_det[k]), nama, dict(zip(BENTUK, pb[k])), float(ph[k]))
        if skor < amb:
            continue
        sel.append({"bbox": [int(v) for v in kotak[k]], "skor": skor, "p_det": float(p_det[k]), "kelas": nama,
                    "diameter_px": float(diam[k]), "diameter_rel": float(d_rel[k]), "mikrosit": bool(mikro[k]),
                    "p_hipokrom": float(ph[k]), "hipokrom": hipo, "bentuk": urut,
                    "p_bentuk": {b: float(v) for b, v in zip(BENTUK, pb[k])}, "tepi": bool(not utuh[k])})
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gambar", type=Path, required=True, help="folder JPG/PNG apusan")
    ap.add_argument("--det", type=Path, default=None, help="bobot detektor: .pt (bawaan) atau .engine hasil ekspor")
    ap.add_argument("--keluar", type=Path, default=None, help="opsional: simpan sel per gambar (JSON)")
    ap.add_argument("--cepat", action="store_true", help="deteksi conf 0.5: ±2x lebih cepat, tidak identik dengan evaluasi")
    a = ap.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    t = time.time()
    model = muat_model(a.det)
    print(f"Model dimuat {time.time() - t:.1f} s")
    gambar = sorted(p for p in a.gambar.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not gambar:
        raise SystemExit(f"Tidak ada gambar di {a.gambar}")
    waktu, hasil, total = [], {}, {}
    for i, p in enumerate(gambar):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        sel = proses_gambar(rgb, model, conf_det=CFG["ambang_skor"] if a.cepat else 0.0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t
        if i:  # gambar pertama = pemanasan
            waktu.append(dt)
        for s in sel:
            total[s["kelas"]] = total.get(s["kelas"], 0) + 1
        hipo = sum(s["hipokrom"] for s in sel if not s["tepi"])
        print(f"{p.name}: {dt:.2f} s, {len(sel)} sel ({hipo} hipokrom){' [pemanasan]' if not i else ''}")
        hasil[p.name] = sel
    if waktu:
        print(f"Rata-rata tanpa pemanasan: {np.mean(waktu):.2f} s/gambar (n={len(waktu)})")
    print("Kelas:", dict(sorted(total.items(), key=lambda kv: -kv[1])))
    if torch.cuda.is_available():
        print(f"Memori GPU puncak (PyTorch): {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
    if a.keluar:
        a.keluar.write_text(json.dumps(hasil), encoding="utf-8")


if __name__ == "__main__":
    main()
