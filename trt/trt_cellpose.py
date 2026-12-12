"""Engine TensorRT sebagai pengganti cp.net (jaringan Cellpose-SAM) di dalam CellposeModel.eval.

Cellpose hanya memakai net.device, net.dtype, net.eval() dan net(X)[:2] (cellpose/core.py _forward, 4.2.1.1), jadi
cukup objek kecil ini; tiling, flow -> mask, dan semua sisanya tetap kode Cellpose.

    from trt.trt_cellpose import pasang_trt
    cp, ensemble, ambang_a = muat_model("bobot", jaringan_cellpose=False)   # tanpa jaringan PyTorch di GPU
    pasang_trt(cp, "trt/cellpose_prune30_fp16.engine")

Engine terikat pada GPU dan versi TensorRT tempat ia dibangun (Orin Nano, TensorRT 10.3): bangun ulang di perangkat
lain, jangan disalin. Lihat trt/README.md.
"""
from __future__ import annotations

import gc
from pathlib import Path

import tensorrt as trt
import torch


class JaringanTRT:
    def __init__(self, engine_path: Path | str, device: torch.device):
        self.device = device
        self.dtype = torch.float32  # masukan/keluaran engine fp32; di dalamnya fp16
        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Engine gagal dimuat (dibangun dengan TensorRT/GPU lain?): {engine_path}")
        self.context = self.engine.create_execution_context()
        self.maks = self.engine.get_tensor_profile_shape("x", 0)[2][0]
        self.stream = torch.cuda.Stream(device)  # stream sendiri: default stream membuat TensorRT sinkron ekstra

    def eval(self):
        return self

    def __call__(self, x: torch.Tensor):
        x = x.to(self.device, torch.float32).contiguous()
        utama = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(utama)  # x selesai disalin sebelum engine membacanya
        keluar = []
        with torch.cuda.stream(self.stream):
            for i in range(0, len(x), self.maks):  # batch Cellpose bisa lebih besar dari profil engine
                xb = x[i:i + self.maks]
                y = torch.empty((len(xb), 3, 256, 256), device=self.device, dtype=torch.float32)
                self.context.set_input_shape("x", tuple(xb.shape))
                self.context.set_tensor_address("x", xb.data_ptr())
                self.context.set_tensor_address("y", y.data_ptr())
                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TensorRT execute_async_v3 gagal")
                keluar.append(y)
        utama.wait_stream(self.stream)
        x.record_stream(self.stream)
        for y in keluar:
            y.record_stream(utama)
        y = torch.cat(keluar) if len(keluar) > 1 else keluar[0]
        # keluaran kedua (style) selalu nol untuk CPSAM (vit.Transformer.forward)
        return y, torch.zeros((len(x), 256), device=self.device)


def pasang_trt(cp, engine_path: Path | str) -> JaringanTRT:
    """Isi cp.net dengan engine TensorRT. cp dari muat_model(jaringan_cellpose=False) (disarankan), atau muat_model biasa:
    jaringan PyTorch (±465 MB bf16) dilepas dulu."""
    device = cp.net.device if cp.net is not None else cp.device
    # Lepas dulu, baru muat engine: keduanya sekaligus kehabisan memori di Orin Nano 8 GB (Myelin minta satu blok
    # ±486 MB untuk bobot).
    cp.net = None
    gc.collect()
    torch.cuda.empty_cache()
    cp.net = JaringanTRT(engine_path, device)
    return cp.net
