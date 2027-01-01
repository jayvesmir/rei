#pragma once

#include "hwy/detect_compiler_arch.h"

#define HWY_DISABLED_TARGETS (HWY_SSSE3 | HWY_SSE4 | HWY_AVX3 | (HWY_AVX3 - 1) | HWY_ALL_SVE)

#if !HWY_ARCH_X86
#define HWY_COMPILE_ONLY_STATIC
#endif
