from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .train import train


def main() -> None:
    assert torch.cuda.is_available(), "smoke requires an NVIDIA CUDA device"
    with tempfile.TemporaryDirectory(prefix="field_fm_smoke_") as directory:
        root = Path(directory)
        shape = (8, 5, 128, 128)
        values = np.zeros(shape, dtype=np.int8)
        values[:, 0, 32:96, 40:88] = 100
        values[:, 1, 48:80, 48:80] = 127
        values[:, 2, 48:80, 48:80] = 32
        values[:, 4, 48:80, 48:80] = -32
        mmap_path = root / "geom.mmap"
        mmap = np.memmap(mmap_path, dtype=np.int8, mode="w+", shape=shape)
        mmap[:] = values
        mmap.flush()
        del mmap
        bitmap_path = root / "valid_bitmap.npy"
        np.save(bitmap_path, np.ones(shape[0], dtype=np.bool_))
        metadata = root / "metadata.json"
        metadata.write_text(
            json.dumps(
                {
                    "mmap_path": mmap_path.name,
                    "shape": list(shape),
                    "dtype": "int8",
                    "scale": [1 / 127] * 5,
                    "zero_point": [0] * 5,
                    "valid_bitmap": bitmap_path.name,
                    "channels": ["I", "S", "U_tilde", "V_tilde", "D"],
                    "order": "NCHW",
                    "quantization": "q=clip(round(x/scale+zero_point),-128,127); x=(q-zp)*scale",
                }
            ),
            encoding="utf-8",
        )
        for mode in ("f0", "f1"):
            config = Config(
                metadata=str(metadata),
                mode=mode,
                output=str(root / mode),
                max_steps=1,
                batch_size=2,
                base_channels=32,
                checkpoint_every=1,
            )
            train(config)
            assert (root / mode / "latest.pt").is_file()
    print("FIELD_FM_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
