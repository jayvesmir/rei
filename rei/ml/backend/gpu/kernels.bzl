"""The kernels that run on a GPU: for each Slang source its variants, and for each variant its defines."""

_FLOATS = {
    "float32": {"ELEMENT": "plain<float>"},
    "float16": {"ELEMENT": "plain<half>"},
    "float16_generic": {"ELEMENT": "float16_bits"},
    "bfloat16": {"ELEMENT": "bfloat16_bits"},
    "float64": {"ELEMENT": "plain<double>"},
    "float64_narrowed": {"ELEMENT": "float64_bits"},
}

_NEAREST_FLOATS = _FLOATS | {"float16": {"ELEMENT": "float16_nearest"}}

_RARE_FUNCTIONS = {
    "float32_rare": _FLOATS["float32"] | {"RARE_FUNCTIONS": "1"},
    "float16_rare": _FLOATS["float16_generic"] | {"RARE_FUNCTIONS": "1"},
    "bfloat16_rare": _FLOATS["bfloat16"] | {"RARE_FUNCTIONS": "1"},
    "float64_rare": _FLOATS["float64_narrowed"] | {"RARE_FUNCTIONS": "1"},
}

_SUMMED_FLOATS = {variant: defines for variant, defines in _FLOATS.items() if variant != "float16"}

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
    "binary": _FLOATS | _INTEGERS | _RARE_FUNCTIONS,
    "chain": {"float32": {}, "float32_rare": {"RARE_FUNCTIONS": "1"}},
    "comparison": _FLOATS | _INTEGERS,
    "convert": _WORDS,
    "convolve": _SUMMED_FLOATS | {
        "float64": _FLOATS["float64"] | {"WIDE_LEAK": "1"},
        "int32": _INTEGERS["int32"],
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
        "float32_8_tall": _convolved("8", "4", "float", "float", "float", "float", IN_PARTS = "1"),
        "float16_8_tall": _convolved("8", "4", "half", "float", "float", "half"),
        "bfloat16_8_tall": _convolved("8", "4", "BFloat16", "float", "float", "BFloat16", NEAREST_BFLOAT16 = "1"),
        "float16_8_tall_to_float32": _convolved("8", "4", "half", "float", "float", "float"),
        "bfloat16_8_tall_to_float32": _convolved("8", "4", "BFloat16", "float", "float", "float"),
    },
    "copy": _WORDS,
    "correlate": _SUMMED_FLOATS,
    "correlate_tiles": {
        "float16_8": {"ELEMENT": "float16_t", "SUM": "float", "SIDE": "8"},
        "int8_8": {"ELEMENT": "int8_t", "SUM": "int", "SIDE": "8"},
        "float16_16": {"ELEMENT": "float16_t", "SUM": "float", "SIDE": "16"},
        "bfloat16_16": {"ELEMENT": "BFloat16", "SUM": "float", "SIDE": "16"},
        "float8_e4m3_16": {"ELEMENT": "FloatE4M3", "SUM": "float", "SIDE": "16"},
        "float8_e5m2_16": {"ELEMENT": "FloatE5M2", "SUM": "float", "SIDE": "16"},
        "int8_16": {"ELEMENT": "int8_t", "SUM": "int", "SIDE": "16"},
    },
    "fold": {"float32": {}},
    "largest_exponent": {"float32": {}},
    "matmul": _SUMMED_FLOATS | {"int32": _INTEGERS["int32"]},
    "merge": {"records": {}},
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
        "float32_8": _tiled("8", "float", "float", "float", "2", "4", "2", SPLITS = "1"),
        "bfloat16_8": _tiled("8", "BFloat16", "float", "BFloat16", "2", "4", "2", SPLITS = "1", NEAREST_BFLOAT16 = "1"),
        "float16_8_split": _tiled("8", "half", "float", "half", "2", "4", "2", SPLITS = "1"),
        "float32_8_in_parts": _tiled("8", "float", "float", "float", "2", "4", "2", SPLITS = "1", IN_PARTS = "1"),
        "float32_8_tall": _tiled("8", "float", "float", "float", "4", "4", "2"),
        "bfloat16_8_tall": _tiled("8", "BFloat16", "float", "BFloat16", "4", "4", "2", NEAREST_BFLOAT16 = "1"),
        "float16_8_tall": _tiled("8", "half", "float", "half", "4", "4", "2"),
        "float32_8_tall_in_parts": _tiled("8", "float", "float", "float", "4", "4", "2", SPLITS = "1", IN_PARTS = "1"),
    },
    "max_pool": _NEAREST_FLOATS,
    "random": {"float32": {}},
    "reduce": _FLOATS | _INTEGERS | {
        "int8": {"ELEMENT": "widened<int8_t, int>"},
        "uint8": {"ELEMENT": "widened<uint8_t, uint>"},
        "int16": {"ELEMENT": "widened<int16_t, int>"},
        "uint16": {"ELEMENT": "widened<uint16_t, uint>"},
    },
    "resize": _NEAREST_FLOATS,
    "resize_slope": _NEAREST_FLOATS,
    "sample": _NEAREST_FLOATS | {
        "scatter": {"ELEMENT": "plain<float>", "SCATTER": "1"},
        "scatter_whole": {"ELEMENT": "plain<float>", "SCATTER": "1", "WHOLE": "1"},
    },
    "sample_positions": _NEAREST_FLOATS,
    "select": _WORDS,
    "sort": _WORDS | {"bits64": _WORDS["bits64"] | {"WIDE": "1"}},
    "take": _WORDS,
    "take_slope": {
        "float32": {"TOTAL": "float"},
        "whole": {"TOTAL": "int64_t", "WHOLE": "1"},
    },
    "unary": _FLOATS | {
        "float64": _FLOATS["float64"] | {"NO_FUNCTIONS": "1"},
    } | _RARE_FUNCTIONS,
    "unfold": {"bits32": _WORDS["bits32"]},
    "winograd_apart": {
        "float32": {},
        "float32_in_sixteens": {"HELD_TOGETHER": "16u"},
    },
    "winograd_together": {
        "float32": {},
        "float32_in_sixteens": {"HELD_TOGETHER": "16u"},
    },
}
