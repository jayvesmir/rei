"""Writes reference.safetensors with the safetensors Python library: one tensor of every dtype the library
writes through torch, and one metadata key. Run it in this directory; the file it writes is checked in.

    python3 reference.py

Needs safetensors 0.8.0 and a torch that has the 8-bit and 4-bit float dtypes.
"""

import torch
from safetensors.torch import save_file

DTYPES = [
    "bool",
    "uint8",
    "int8",
    "int16",
    "uint16",
    "float16",
    "bfloat16",
    "int32",
    "uint32",
    "float32",
    "complex64",
    "float64",
    "int64",
    "uint64",
    "float8_e5m2",
    "float8_e4m3fn",
    "float8_e8m0fnu",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float4_e2m1fn_x2",
]


def tensor(dtype, count):
    width = dtype.itemsize
    pattern = torch.arange(count * width, dtype=torch.uint8) * 37 + 11

    if dtype == torch.bool:
        return (pattern % 2).view(torch.bool)

    return pattern.view(dtype)


tensors = {"scalar": torch.tensor(1.5, dtype=torch.float32), "empty": torch.zeros((0, 4), dtype=torch.float32)}

for index, name in enumerate(DTYPES):
    tensors[f"layer.{index % 3}.{name}"] = tensor(getattr(torch, name), 6).reshape(2, 3)

save_file(tensors, "reference.safetensors", metadata={"format": "pt"})
