"""Writes reference.safetensors: what PyTorch computes for convolutions, resized and sampled pictures, their slopes,
and five steps of AdamW. Everything is computed on the CPU in float64. The file it writes is checked in.

    python3 reference.py            writes the file beside this script
    python3 reference.py --check    ends with status 1 when the checked-in file differs

The numbers of `convolve`, `sample` and the even `resize` cases are exact in every floating type down to bfloat16.
`options` holds the two strides, paddings and dilations, the groups, and 1 for a transposed convolution. Positions are
x and y in pixels. Needs numpy and torch 2.
"""

import json
import pathlib
import sys

import numpy
import torch
import torch.nn.functional as functional

FILE = pathlib.Path(__file__).with_name("reference.safetensors")
DTYPES = {"int8": "I8", "int16": "I16", "uint32": "U32", "float32": "F32", "float64": "F64"}

chosen = numpy.random.RandomState(20261223)
tensors = {}


def store(name, values, dtype):
    exact = values.detach().numpy()
    tensors[name] = exact.astype(dtype)
    assert dtype == "float64" or (tensors[name] == exact).all(), name


def store_exact(name, values, dtype):
    assert (values.to(torch.bfloat16).to(torch.float64) == values).all(), name
    store(name, values, dtype)


def whole(shape, lowest, highest):
    return torch.from_numpy(chosen.randint(lowest, highest + 1, shape).astype("float64"))


def convolve(index, value, weight, bias, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, transposed=False,
             lowest=-3):
    name = f"convolve.{index}"
    value = whole(value, lowest, 3).requires_grad_()
    weight = whole(weight, max(lowest, -2), 2).requires_grad_()
    outputs = weight.shape[1] * groups if transposed else weight.shape[0]
    bias = whole((outputs,), 2 * lowest, 6).requires_grad_() if bias else None

    call = functional.conv_transpose2d if transposed else functional.conv2d
    result = call(value, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    slope = whole(result.shape, -1, 1)
    result.backward(slope)

    store(f"{name}.options", torch.tensor([*stride, *padding, *dilation, groups, transposed]), "uint32")
    store(f"{name}.value", value, "int8")
    store(f"{name}.weight", weight, "int8")
    store_exact(f"{name}.result", result, "int16")
    store(f"{name}.slope", slope, "int8")
    store_exact(f"{name}.value_slope", value.grad, "int16")
    store_exact(f"{name}.weight_slope", weight.grad, "int16")
    if bias is not None:
        store(f"{name}.bias", bias, "int8")
        store_exact(f"{name}.bias_slope", bias.grad, "int16")


def resize(index, shape, size, exact):
    name = f"resize.{index}"
    value = whole(shape, -3, 3).requires_grad_()
    result = functional.interpolate(value, size=size, mode="bilinear", align_corners=False)
    slope = whole(result.shape, -1, 1)
    result.backward(slope)

    keep, dtype = (store_exact, "float32") if exact else (store, "float64")
    store(f"{name}.value", value, "int8")
    keep(f"{name}.result", result, dtype)
    store(f"{name}.slope", slope, "int8")
    keep(f"{name}.value_slope", value.grad, dtype)


def sample(index, shape, size):
    name = f"sample.{index}"
    batch, _, height, width = shape
    value = whole(shape, -3, 3).requires_grad_()
    columns = whole((batch, 1, *size), -6, 4 * width + 2) / 4
    rows = whole((batch, 1, *size), -6, 4 * height + 2) / 4
    positions = torch.cat([columns, rows], 1).requires_grad_()

    largest = torch.tensor([width - 1, height - 1], dtype=torch.float64)
    grid = positions.permute(0, 2, 3, 1) * 2 / largest - 1
    result = functional.grid_sample(value, grid, mode="bilinear", padding_mode="border", align_corners=True)
    slope = whole(result.shape, -1, 1)
    result.backward(slope)

    store(f"{name}.value", value, "int8")
    store(f"{name}.positions", positions, "float32")
    store_exact(f"{name}.result", result, "float32")
    store(f"{name}.slope", slope, "int8")
    store_exact(f"{name}.value_slope", value.grad, "float32")
    store(f"{name}.positions_slope", positions.grad, "float32")


def adamw():
    parameters = [whole(shape, -16, 16).div(8).requires_grad_() for shape in [(3, 5), (4,)]]
    optimizer = torch.optim.AdamW(parameters, lr=1e-2, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.1)
    for place, parameter in enumerate(parameters):
        store(f"adamw.{place}.start", parameter, "float64")

    for step in range(5):
        for group in optimizer.param_groups:
            group["lr"] = 1e-2 / (step + 1)
        for place, parameter in enumerate(parameters):
            parameter.grad = whole(parameter.shape, -16, 16).div(4)
            store(f"adamw.{place}.slope.{step}", parameter.grad, "float64")
        optimizer.step()
        for place, parameter in enumerate(parameters):
            store(f"adamw.{place}.result.{step}", parameter, "float64")


def packed():
    header, content = {}, b""
    for name, values in sorted(tensors.items(), key=lambda item: (-item[1].itemsize, item[0])):
        begin = len(content)
        content += values.astype(values.dtype.newbyteorder("<")).tobytes()
        offsets = [begin, len(content)]
        header[name] = {"dtype": DTYPES[values.dtype.name], "shape": list(values.shape), "data_offsets": offsets}

    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + content


convolve(0, (1, 19, 6, 37), (35, 19, 3, 3), True, padding=(1, 1))
convolve(1, (2, 16, 9, 34), (32, 16, 3, 3), True, stride=(2, 2), padding=(1, 1))
convolve(2, (1, 20, 5, 19), (20, 18, 4, 4), True, stride=(2, 2), padding=(1, 1), transposed=True)
convolve(3, (1, 3, 4, 5), (2, 3, 2, 2), True, padding=(1, 1), lowest=0)
convolve(4, (1, 17, 9, 11), (5, 17, 3, 2), True, stride=(2, 1), padding=(1, 2), dilation=(2, 3))
convolve(5, (2, 4, 5, 6), (6, 2, 3, 3), False, stride=(1, 2), padding=(0, 1), groups=2)
convolve(6, (2, 6, 4, 3), (6, 2, 3, 2), True, stride=(3, 2), padding=(2, 0), dilation=(2, 1), groups=2,
         transposed=True)
convolve(7, (1, 3, 3, 4), (3, 4, 1, 2), True, stride=(2, 3), transposed=True)
convolve(8, (3, 1, 10, 11), (1, 1, 3, 3), False, stride=(3, 3), padding=(1, 1))
convolve(9, (1, 2, 3, 3), (3, 2, 5, 5), True, padding=(2, 2))

resize(0, (2, 3, 4, 6), (8, 12), True)
resize(1, (1, 2, 8, 12), (4, 6), True)
resize(2, (1, 2, 3, 4), (12, 16), False)
resize(3, (1, 1, 16, 8), (1, 2), True)
resize(4, (2, 2, 3, 5), (7, 4), False)
resize(5, (1, 2, 9, 7), (5, 20), False)

sample(0, (2, 3, 5, 9), (4, 7))
sample(1, (1, 2, 9, 5), (6, 3))

adamw()

written = packed()
assert len(written) < 256 * 1024
if "--check" in sys.argv:
    same = FILE.read_bytes() == written
    print(f"{FILE.name} is {'' if same else 'not '}what this script writes")
    sys.exit(0 if same else 1)
FILE.write_bytes(written)
print(f"{len(tensors)} tensors, {len(written)} bytes")
