"""Writes reference.safetensors: what PyTorch computes for convolutions, resized and sampled pictures, their slopes,
and five steps of AdamW, and layers.safetensors: the same for pools, norms, losses, lookups, stacks of matrices,
attention, recurrent cells and SGD, and random numbers. Everything is computed on the CPU in float64. Both files are
checked in.

    python3 reference.py            writes the files beside this script
    python3 reference.py --check    ends with status 1 when a checked-in file differs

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

FOLDER = pathlib.Path(__file__).parent
DTYPES = {"int8": "I8", "int16": "I16", "int32": "I32", "uint32": "U32", "float32": "F32", "float64": "F64"}

LOGARITHM = [1.16992474, -0.416255981, 0.191343963, -0.0976869836, 0.0522617064, -0.0291830543, 0.0204903465,
             -0.0123706432]
CENTRE = [2.21791959, 0.23928301, -0.00346882478, -0.000480987743, 6.78254146e-05, -2.05909487e-06, -3.91131238e-07,
          3.81981309e-08]
TAIL = [5.03539705, 0.132769704, -0.00163078925, 3.89628258e-05, -1.22604422e-06, 4.396097e-08, -5.57591695e-10,
        -2.937596e-11]

torch.set_num_threads(1)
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


def drawn(shape):
    return torch.from_numpy(chosen.standard_normal(shape)).requires_grad_()


def store_call(name, call, **inputs):
    result = call(**inputs)
    slope = torch.from_numpy(chosen.standard_normal(result.shape))
    result.backward(slope)
    store(f"{name}.result", result, "float64")
    store(f"{name}.slope", slope, "float64")
    for key, value in inputs.items():
        store(f"{name}.{key}", value, "float64")
        store(f"{name}.{key}_slope", value.grad, "float64")


def max_pool(index, shape, window, stride, padding):
    name = f"max_pool.{index}"
    count = int(numpy.prod(shape))
    value = torch.from_numpy(chosen.permutation(count).reshape(shape) - count // 2.0).requires_grad_()
    result = functional.max_pool2d(value, window, stride, padding)
    slope = whole(result.shape, -3, 3)
    result.backward(slope)
    store(f"{name}.options", torch.tensor([*window, *stride, *padding]), "uint32")
    store_exact(f"{name}.value", value, "int16")
    store_exact(f"{name}.result", result, "int16")
    store(f"{name}.slope", slope, "int8")
    store_exact(f"{name}.value_slope", value.grad, "int8")


def average_pool(index, shape, window, stride, padding):
    store(f"average_pool.{index}.options", torch.tensor([*window, *stride, *padding]), "uint32")
    store_call(f"average_pool.{index}", lambda value: functional.avg_pool2d(value, window, stride, padding),
               value=drawn(shape))


def batch_norm(index, shape, momentum, epsilon):
    name = f"batch_norm.{index}"
    channels = shape[1]
    mean, variance = drawn((channels,)).detach(), drawn((channels,)).detach().square() + 0.5
    store(f"{name}.mean", mean, "float64")
    store(f"{name}.variance", variance, "float64")

    def call(training):
        return lambda value, weight, bias: functional.batch_norm(value, mean, variance, weight, bias, training,
                                                                 momentum, epsilon)

    store_call(f"{name}.used", call(False), value=drawn(shape), weight=drawn((channels,)), bias=drawn((channels,)))
    store_call(f"{name}.trained", call(True), value=drawn(shape), weight=drawn((channels,)), bias=drawn((channels,)))
    store(f"{name}.new_mean", mean, "float64")
    store(f"{name}.new_variance", variance, "float64")


def losses():
    targets = torch.from_numpy(chosen.randint(0, 7, (3, 4)))
    store("cross_entropy.targets", targets, "int32")
    store_call("cross_entropy", lambda scores: functional.cross_entropy(scores.flatten(0, 1), targets.flatten()),
               scores=drawn((3, 4, 7)))
    chances = torch.from_numpy(chosen.random_sample((3, 5)))
    store("binary_cross_entropy.targets", chances, "float64")
    scores = drawn((3, 5)).detach()
    scores[1, 2] = 0
    store_call("binary_cross_entropy",
               lambda scores: functional.binary_cross_entropy_with_logits(scores, chances), scores=scores.requires_grad_())


def take(index, rows, places):
    name = f"take.{index}"
    table = whole(rows, -100, 100).requires_grad_()
    indices = torch.from_numpy(chosen.randint(0, rows[0], places))
    result = table[indices]
    slope = whole(result.shape, -8, 8)
    result.backward(slope)
    store(f"{name}.table", table, "int8")
    store(f"{name}.indices", indices, "int32")
    store(f"{name}.result", result, "int8")
    store(f"{name}.slope", slope, "int8")
    store_exact(f"{name}.table_slope", table.grad, "int16")


def matmul(index, left, right):
    name = f"matmul.{index}"
    left, right = whole(left, -2, 2).requires_grad_(), whole(right, -2, 2).requires_grad_()
    result = left @ right
    slope = whole(result.shape, -1, 1)
    result.backward(slope)
    store(f"{name}.left", left, "int8")
    store(f"{name}.right", right, "int8")
    store_exact(f"{name}.result", result, "int16")
    store(f"{name}.slope", slope, "int8")
    store_exact(f"{name}.left_slope", left.grad, "int16")
    store_exact(f"{name}.right_slope", right.grad, "int16")


def attention():
    store_call("attention.open", lambda query, key, value: functional.scaled_dot_product_attention(query, key, value),
               query=drawn((2, 2, 3, 4)), key=drawn((2, 2, 5, 4)), value=drawn((2, 2, 5, 3)))
    store_call("attention.causal",
               lambda query, key, value: functional.scaled_dot_product_attention(query, key, value, is_causal=True),
               query=drawn((3, 6, 4)), key=drawn((3, 6, 4)), value=drawn((3, 6, 4)))


def recurrent(name, cell):
    steps, batch, inputs, outputs = 35, 2, 3, 4
    cell = cell(inputs, outputs, dtype=torch.float64)
    weights = dict(cell.named_parameters())
    for weight in weights.values():
        weight.data = drawn(weight.shape).detach() / 2
    start = [drawn((batch, outputs)).detach() for _ in range(2 if name == "lstm" else 1)]
    values = drawn((steps, batch, inputs))
    store(f"{name}.value", values, "float64")
    for place, state in enumerate(start):
        store(f"{name}.start.{place}", state, "float64")

    state = tuple(start) if name == "lstm" else start[0]
    results = []
    for value in values:
        state = cell(value, state)
        results.append(state[0] if name == "lstm" else state)
    result = torch.stack(results)
    slope = drawn(result.shape).detach()
    result.backward(slope)
    store(f"{name}.result", result, "float64")
    store(f"{name}.slope", slope, "float64")
    store(f"{name}.value_slope", values.grad, "float64")
    for key, weight in weights.items():
        store(f"{name}.{key}", weight, "float64")
        store(f"{name}.{key}_slope", weight.grad, "float64")


def sgd():
    parameters = [whole(shape, -16, 16).div(8).requires_grad_() for shape in [(3, 5), (4,)]]
    optimizer = torch.optim.SGD(parameters, lr=1e-2, momentum=0.8, weight_decay=0.1)
    for place, parameter in enumerate(parameters):
        store(f"sgd.{place}.start", parameter, "float64")

    for step in range(5):
        for group in optimizer.param_groups:
            group["lr"] = 1e-2 / (step + 1)
        for place, parameter in enumerate(parameters):
            parameter.grad = whole(parameter.shape, -16, 16).div(4)
            store(f"sgd.{place}.slope.{step}", parameter.grad, "float64")
        optimizer.step()
        for place, parameter in enumerate(parameters):
            store(f"sgd.{place}.result.{step}", parameter, "float64")


# Threefry 2x32 with 20 rounds, by J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw ("Parallel random numbers: as
# easy as 1, 2, 3", 2011), adapted from Random123's threefry2x32 (https://github.com/DEShawResearch/random123,
# Copyright 2010-2011, D. E. Shaw Research, 3-clause BSD license).
def threefry(key, count):
    word = numpy.uint32
    keys = [word(key[0]), word(key[1]), word(0x1BD11BDA) ^ word(key[0]) ^ word(key[1])]
    left, right = numpy.arange(count, dtype=word) + keys[0], numpy.zeros(count, dtype=word) + keys[1]
    for turn in range(20):
        left = left + right
        shift = word([13, 15, 26, 6, 17, 29, 16, 24][turn % 8])
        right = (right << shift | right >> word(32 - shift)) ^ left
        if turn % 4 == 3:
            place = turn // 4 + 1
            left = left + keys[place % 3]
            right = right + keys[(place + 1) % 3] + word(place)
    return numpy.stack([left, right], 1).reshape(-1)


def horner(place, factors):
    total = numpy.full(place.shape, factors[-1], "float32")
    for factor in factors[-2::-1]:
        total = total * place + numpy.float32(factor)
    return total


# The inverse of the normal distribution, by M. Giles ("Approximating the erfinv function", 2011, GPU Computing Gems
# Jade Edition, https://people.maths.ox.ac.uk/gilesm/codes/erfinv), with polynomials fitted for rei.
def normal(words):
    whole_number, single = numpy.uint32, numpy.float32
    twice = words << whole_number(1) | whole_number(1)
    share, apart = twice.astype(single) * single(2.0**-32), (~twice).astype(single) * single(2.0**-32)
    bits = (share * (single(2) - share)).view(whole_number)
    exponent = ((bits >> whole_number(23)).astype("int32") - 127).astype(single)
    part = (bits & whole_number(0x7FFFFF) | whole_number(0x3F800000)).view(single)
    depth = -(exponent + (part - single(1)) * horner(part - single(1.5), LOGARITHM))
    size = apart * numpy.where(depth < 8, horner(depth - single(4), CENTRE), horner(depth - single(20), TAIL))
    return numpy.where(words >> whole_number(31), -size, size).astype(single)


def random_numbers():
    for index, key in enumerate([(0, 0), (7, 0), (0xFFFFFFFF, 0x89ABCDEF)]):
        words = threefry(key, 500)
        tensors[f"random.{index}.key"] = numpy.array(key, dtype="uint32")
        tensors[f"random.{index}.words"] = words
        tensors[f"random.{index}.normal"] = normal(words)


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

written = {"reference.safetensors": packed()}
tensors.clear()
max_pool(0, (2, 2, 6, 4), (2, 2), (2, 2), (0, 0))
max_pool(1, (2, 2, 7, 6), (3, 3), (2, 2), (1, 1))
max_pool(2, (1, 3, 5, 8), (3, 2), (1, 3), (1, 0))
average_pool(0, (2, 2, 5, 4), (2, 2), (2, 2), (0, 0))
average_pool(1, (1, 2, 7, 6), (3, 3), (2, 2), (1, 1))
batch_norm(0, (3, 4, 2, 5), 0.1, 1e-5)
batch_norm(1, (5, 3), 0.3, 0.02)
store_call("group_norm", lambda value, weight, bias: functional.group_norm(value, 2, weight, bias, 0.01),
           value=drawn((2, 6, 3, 2)), weight=drawn((6,)), bias=drawn((6,)))
store_call("layer_norm", lambda value, weight, bias: functional.layer_norm(value, (5,), weight, bias, 0.01),
           value=drawn((2, 3, 5)), weight=drawn((5,)), bias=drawn((5,)))
store_call("rms_norm", lambda value, weight: functional.rms_norm(value, (5,), weight, 0.01),
           value=drawn((2, 3, 5)), weight=drawn((5,)))
store_call("gelu", lambda value: functional.gelu(value * 3, approximate="tanh"), value=drawn((4, 6)))
store_call("softmax", lambda value: torch.softmax(value * 3, 1), value=drawn((2, 5, 3)))
store_call("log_softmax", lambda value: torch.log_softmax(value * 3, 1), value=drawn((2, 3, 5)))
losses()
take(0, (6, 5), (2, 4))
take(1, (9,), (7,))
take(2, (4, 2, 3), (1, 6))
matmul(0, (2, 3, 4, 5), (2, 3, 5, 2))
matmul(1, (3, 1, 5, 4), (2, 4, 3))
matmul(2, (2, 3, 4, 5), (5, 6))
matmul(3, (4, 5), (3, 5, 2))
matmul(4, (3, 35, 40), (3, 40, 33))
attention()
recurrent("lstm", torch.nn.LSTMCell)
recurrent("gru", torch.nn.GRUCell)
sgd()
random_numbers()
max_pool(3, (1, 2, 7, 6), (3, 3), (3, 3), (0, 0))
written["layers.safetensors"] = packed()

assert all(len(content) < 256 * 1024 for content in written.values())
status = 0
for name, content in written.items():
    if "--check" in sys.argv:
        same = (FOLDER / name).read_bytes() == content
        print(f"{name} is {'' if same else 'not '}what this script writes")
        status |= not same
    else:
        (FOLDER / name).write_bytes(content)
        print(f"{name}: {len(content)} bytes")
sys.exit(status)
