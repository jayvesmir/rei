#pragma once

#include "rei/log/async.hpp"
#include "rei/log/console.hpp"
#include "rei/log/error_code.hpp"
#if !defined(__wasm__)
#include "rei/log/file.hpp"
#endif
#include "rei/log/format.hpp"
#include "rei/log/format_string.hpp"
#include "rei/log/logger.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/print.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"
