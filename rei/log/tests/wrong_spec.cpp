#include "rei/log/logger.hpp"

namespace rei::log::tests {
    auto log_one_line(const log::logger& out, double seconds) -> void {
#if defined(REI_LOG_WRONG_SPEC)
        out.info("took {took:d} s", seconds);
#else
        out.info("took {took:.2f} s", seconds);
#endif
    }
} // namespace rei::log::tests
