#include "rei/log/detail/thread_id.hpp"

#include <cstdint>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rei::log::detail {
    namespace {
        auto system_thread_id() noexcept -> std::uint64_t {
#if defined(_WIN32)
            return GetCurrentThreadId();
#elif defined(__APPLE__)
            auto number = std::uint64_t{};
            pthread_threadid_np(nullptr, &number);
            return number;
#elif defined(__linux__)
            return static_cast<std::uint64_t>(syscall(SYS_gettid));
#else
            return 0;
#endif
        }
    } // namespace

    auto thread_id() noexcept -> std::uint64_t {
        static thread_local const auto number = system_thread_id();
        return number;
    }
} // namespace rei::log::detail
