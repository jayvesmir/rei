#include "rei/log/print.hpp"

#include <utility>

#include "rei/log/console.hpp"
#include "rei/log/format.hpp"
#include "rei/log/sink.hpp"

namespace rei::log {
    auto detail::console_with(log::any_format format) -> log::any_sink {
        return log::console{{.format = std::move(format)}};
    }
} // namespace rei::log
