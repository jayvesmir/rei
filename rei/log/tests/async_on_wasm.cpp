#include <vector>

#include "rei/log/async.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    auto async_of_a_sink() -> log::async {
        return log::async{{}, log::memory{}};
    }

    auto async_of_a_list() -> log::async {
        return log::async{{}, std::vector{log::any_sink{log::memory{}}}};
    }
} // namespace rei::log::tests
