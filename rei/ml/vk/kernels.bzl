"""The kernels of //rei/ml:vk: for each Slang source its variants, and for each variant its defines."""

_FLOATS = {
    "float32": {"ELEMENT": "plain<float>"},
    "float16": {"ELEMENT": "plain<half>"},
    "float16_generic": {"ELEMENT": "float16_bits"},
    "bfloat16": {"ELEMENT": "bfloat16_bits"},
    "float64": {"ELEMENT": "plain<double>"},
    "float64_narrowed": {"ELEMENT": "float64_bits"},
}

_INTEGERS = {
    "int8": {"ELEMENT": "plain<int8_t>"},
    "uint8": {"ELEMENT": "plain<uint8_t>"},
    "int16": {"ELEMENT": "plain<int16_t>"},
    "uint16": {"ELEMENT": "plain<uint16_t>"},
    "int32": {"ELEMENT": "plain<int>"},
    "uint32": {"ELEMENT": "plain<uint>"},
    "int64": {"ELEMENT": "plain<int64_t>"},
    "uint64": {"ELEMENT": "plain<uint64_t>"},
}

_WORDS = {
    "bits8": {"WORD": "uint8_t"},
    "bits16": {"WORD": "uint16_t"},
    "bits32": {"WORD": "uint"},
    "bits64": {"WORD": "uint2"},
}

def _tiled(size, element, total, result, rows, columns, unroll, **more):
    return dict(
        ELEMENT = element,
        SUM = total,
        RESULT = result,
        TILE_ROWS = size,
        TILE_COLUMNS = size,
        TILE_INNER = size,
        ROWS = rows,
        COLUMNS = columns,
        UNROLL = unroll,
        **more
    )

def _convolved(side, lines, element, products, total, result, **more):
    return dict(
        ELEMENT = element,
        SUM = products,
        TOTAL = total,
        RESULT = result,
        SIDE = side,
        LINES = lines,
        **more
    )

KERNELS = {
    "binary": _FLOATS | _INTEGERS,
    "chain": {"float32": {}},
    "comparison": _FLOATS | _INTEGERS,
    "convert": _WORDS,
    "convolve": {
        "float32": {"ELEMENT": "plain<float>"},
        "float16_generic": {"ELEMENT": "float16_bits"},
        "bfloat16": {"ELEMENT": "bfloat16_bits"},
        "float64": {"ELEMENT": "plain<double>", "WIDE_LEAK": "1"},
        "float64_narrowed": {"ELEMENT": "float64_bits"},
        "int32": {"ELEMENT": "plain<int>"},
    },
    "convolve_tiles": {
        "float16_8": _convolved("8", "1", "half", "float", "float", "half"),
        "int8_8": _convolved("8", "1", "int8_t", "int", "int", "int"),
        "uint8_8": _convolved("8", "1", "uint8_t", "uint", "uint", "uint"),
        "float16_16": _convolved("16", "1", "half", "float", "float", "half"),
        "bfloat16_16": _convolved("16", "1", "BFloat16", "float", "float", "BFloat16", NEAREST_BFLOAT16 = "1"),
        "float8_e4m3_16": _convolved("16", "1", "FloatE4M3", "float", "float", "float"),
        "float8_e5m2_16": _convolved("16", "1", "FloatE5M2", "float", "float", "float"),
        "int8_16": _convolved("16", "1", "int8_t", "int", "int", "int"),
        "uint8_16": _convolved("16", "1", "uint8_t", "uint", "uint", "uint"),
        "float16_16_tall": _convolved("16", "4", "half", "float", "float", "half"),
        "bfloat16_16_tall": _convolved("16", "4", "BFloat16", "float", "float", "BFloat16", NEAREST_BFLOAT16 = "1"),
        "float8_e4m3_16_tall": _convolved("16", "4", "FloatE4M3", "float", "float", "float"),
        "float8_e5m2_16_tall": _convolved("16", "4", "FloatE5M2", "float", "float", "float"),
        "int8_16_tall": _convolved("16", "4", "int8_t", "int", "int", "int"),
        "uint8_16_tall": _convolved("16", "4", "uint8_t", "uint", "uint", "uint"),
        "float16_8_to_float32": _convolved("8", "1", "half", "float", "float", "float"),
        "int8_8_to_float32": _convolved("8", "1", "int8_t", "int", "float", "float"),
        "float16_16_to_float32": _convolved("16", "1", "half", "float", "float", "float"),
        "bfloat16_16_to_float32": _convolved("16", "1", "BFloat16", "float", "float", "float"),
        "int8_16_to_float32": _convolved("16", "1", "int8_t", "int", "float", "float"),
        "float16_16_tall_to_float32": _convolved("16", "4", "half", "float", "float", "float"),
        "bfloat16_16_tall_to_float32": _convolved("16", "4", "BFloat16", "float", "float", "float"),
        "int8_16_tall_to_float32": _convolved("16", "4", "int8_t", "int", "float", "float"),
    },
    "copy": _WORDS,
    "correlate": {
        "float32": {"ELEMENT": "plain<float>"},
        "float16_generic": {"ELEMENT": "float16_bits"},
        "bfloat16": {"ELEMENT": "bfloat16_bits"},
        "float64": {"ELEMENT": "plain<double>"},
        "float64_narrowed": {"ELEMENT": "float64_bits"},
    },
    "correlate_tiles": {
        "float16_8": {"ELEMENT": "float16_t", "SUM": "float", "SIDE": "8"},
        "int8_8": {"ELEMENT": "int8_t", "SUM": "int", "SIDE": "8"},
        "float16_16": {"ELEMENT": "float16_t", "SUM": "float", "SIDE": "16"},
        "bfloat16_16": {"ELEMENT": "BFloat16", "SUM": "float", "SIDE": "16"},
        "float8_e4m3_16": {"ELEMENT": "FloatE4M3", "SUM": "float", "SIDE": "16"},
        "float8_e5m2_16": {"ELEMENT": "FloatE5M2", "SUM": "float", "SIDE": "16"},
        "int8_16": {"ELEMENT": "int8_t", "SUM": "int", "SIDE": "16"},
    },
    "largest_exponent": {"float32": {}},
    "matmul": {
        "float32": {"ELEMENT": "plain<float>"},
        "float16_generic": {"ELEMENT": "float16_bits"},
        "bfloat16": {"ELEMENT": "bfloat16_bits"},
        "float64": {"ELEMENT": "plain<double>"},
        "float64_narrowed": {"ELEMENT": "float64_bits"},
        "int32": {"ELEMENT": "plain<int>"},
    },
    "matrices": {
        "float16_8": _tiled("8", "half", "float", "half", "2", "4", "2"),
        "int8_8": _tiled("8", "int8_t", "int", "int", "2", "2", "1"),
        "uint8_8": _tiled("8", "uint8_t", "uint", "uint", "1", "2", "2"),
        "float16_16": _tiled("16", "half", "float", "half", "4", "8", "4"),
        "bfloat16_16": _tiled("16", "BFloat16", "float", "BFloat16", "4", "8", "4", NEAREST_BFLOAT16 = "1"),
        "float8_e4m3_16": _tiled("16", "FloatE4M3", "float", "float", "4", "8", "4"),
        "float8_e5m2_16": _tiled("16", "FloatE5M2", "float", "float", "4", "8", "4"),
        "int8_16": _tiled("16", "int8_t", "int", "int", "4", "8", "4"),
        "uint8_16": _tiled("16", "uint8_t", "uint", "uint", "4", "8", "4"),
        "float16_16_narrow": _tiled("16", "half", "float", "half", "4", "4", "4"),
        "bfloat16_16_narrow": _tiled("16", "BFloat16", "float", "BFloat16", "4", "4", "4", NEAREST_BFLOAT16 = "1"),
        "float8_e4m3_16_narrow": _tiled("16", "FloatE4M3", "float", "float", "4", "4", "4"),
        "float8_e5m2_16_narrow": _tiled("16", "FloatE5M2", "float", "float", "4", "4", "4"),
        "int8_16_narrow": _tiled("16", "int8_t", "int", "int", "4", "4", "4"),
        "uint8_16_narrow": _tiled("16", "uint8_t", "uint", "uint", "4", "4", "4"),
    },
    "max_pool": _FLOATS | {"float16": {"ELEMENT": "float16_nearest"}},
    "random": {"float32": {}},
    "reduce": _FLOATS | _INTEGERS | {
        "int8": {"ELEMENT": "widened<int8_t, int>"},
        "uint8": {"ELEMENT": "widened<uint8_t, uint>"},
        "int16": {"ELEMENT": "widened<int16_t, int>"},
        "uint16": {"ELEMENT": "widened<uint16_t, uint>"},
    },
    "resize": _FLOATS | {"float16": {"ELEMENT": "float16_nearest"}},
    "resize_slope": _FLOATS | {"float16": {"ELEMENT": "float16_nearest"}},
    "sample": _FLOATS | {
        "float16": {"ELEMENT": "float16_nearest"},
        "scatter": {"ELEMENT": "plain<float>", "SCATTER": "1"},
        "scatter_whole": {"ELEMENT": "plain<float>", "SCATTER": "1", "WHOLE": "1"},
    },
    "sample_positions": _FLOATS | {"float16": {"ELEMENT": "float16_nearest"}},
    "select": _WORDS,
    "take": _WORDS,
    "take_slope": {
        "float32": {"TOTAL": "float"},
        "whole": {"TOTAL": "int64_t", "WHOLE": "1"},
    },
    "unary": _FLOATS | {
        "float64": _FLOATS["float64"] | {"NO_FUNCTIONS": "1"},
    },
    "winograd_apart": {"float32": {}},
    "winograd_together": {"float32": {}},
}
