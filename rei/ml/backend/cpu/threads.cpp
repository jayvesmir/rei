#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/thread_pool/topology.h"

#include "rei/ml/backend/cpu/threads.hpp"

namespace rei::ml::backend::cpu {
    auto fast_cores() -> std::size_t {
        const auto allowed = hwy::ThreadPool::MaxThreads() + 1;
#if defined(__APPLE__)
        auto count = std::int32_t{};
        auto size = sizeof(count);
        const auto found = sysctlbyname("hw.perflevel0.physicalcpu", &count, &size, nullptr, 0) == 0;
        return found && count > 0 ? std::min(allowed, static_cast<std::size_t>(count)) : allowed;
#else
        auto cores = 0uz;
        for (const auto& package : hwy::Topology{}.packages) {
            cores += package.cores.size();
        }

        return cores > 0 ? std::min(allowed, cores) : allowed;
#endif
    }
} // namespace rei::ml::backend::cpu
