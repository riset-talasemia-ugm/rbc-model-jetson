"""Ekspor jaringan Cellpose-SAM prune30 (encoder ViT + kepala flow) ke ONNX, untuk dibangun jadi engine TensorRT.

    python trt/ekspor_onnx.py            # -> trt/cellpose_prune30.onnx

Bobot diambil fp32 langsung dari bobot/cellpose_prune30.pth (bukan dari salinan bfloat16 di memori), masukan
(B, 3, 256, 256) dengan B dinamis, keluaran hanya flow+cellprob (B, 3, 256, 256); keluaran kedua Cellpose (style)
selalu nol untuk CPSAM sehingga tidak diekspor (lihat trt_cellpose.py).
"""
import sys
import time
from pathlib import Path

import torch

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))

from inferensi import ROOT, muat_model  # noqa: E402


class Jaringan(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[0]


def main(keluar: Path = DIR / "cellpose_prune30.onnx", opset: int = 17):
    cp, _, _ = muat_model(ROOT / "bobot")
    net = cp.net.float()
    net.load_state_dict(torch.load(ROOT / "bobot" / "cellpose_prune30.pth", map_location="cpu", weights_only=False))
    net.eval()
    m = Jaringan(net).eval()
    # contoh batch 1: tracing fp32 batch 4 kehabisan memori di Orin Nano; B tetap dinamis di ONNX
    x = torch.randn(1, 3, 256, 256, device=next(net.parameters()).device)
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(m, (x,), str(keluar), opset_version=opset, input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, do_constant_folding=True)
    print(f"ONNX: {keluar} ({keluar.stat().st_size / 2**20:.0f} MB, {time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
