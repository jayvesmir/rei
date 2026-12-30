#include <algorithm>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/detail/access.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/timer.hpp"

namespace rei::gpu::vk {
    timer::state::~state() {
        if (handle != VK_NULL_HANDLE) {
            device->retire({.label = detail::label(name, "timer"), .query_pool = handle});
        }
    }

    timer::timer(std::shared_ptr<timer::state> state) noexcept : m_state(std::move(state)) {}

    auto timer::make(const vk::device& device, const vk::timer_options& options)
        -> std::expected<vk::timer, rei::error> {
        const auto& context = *device.m_state;
        const auto what = detail::quoted(options.name, "timer");

        if (options.marks == 0) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("{}: marks is 0", what),
            });
        }
        if (context.timestamp_bits == 0) {
            return std::unexpected(rei::error{
                vk::error_code::missing_feature,
                std::format("{}: the graphics or the compute queue of '{}' has no timestamps", what,
                            context.physical.name),
            });
        }

        auto state = std::make_shared<timer::state>();
        state->device = device.m_state;
        state->marks = options.marks;
        state->writers.resize(options.marks);
        state->name = options.name;

        const auto info = VkQueryPoolCreateInfo{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = options.marks,
        };
        if (const auto result =
                context.table.vkCreateQueryPool(context.handle, &info, nullptr, &state->handle);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateQueryPool", what));
        }

        context.table.vkResetQueryPool(context.handle, state->handle, 0, options.marks);
        context.name(VK_OBJECT_TYPE_QUERY_POOL, reinterpret_cast<std::uint64_t>(state->handle), options.name);

        return vk::timer{std::move(state)};
    }

    auto timer::read() -> std::expected<std::vector<std::chrono::nanoseconds>, rei::error> {
        auto& state = *m_state;
        auto& context = *state.device;
        const auto what = std::format("read of {}", detail::quoted(state.name, "timer"));

        context.collect();
        {
            const auto lock = std::scoped_lock{context.mutex};
            if (std::ranges::any_of(state.writers, [&](std::optional<std::uint64_t> writer) -> bool {
                    return writer && context.unfinished.contains(*writer);
                })) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: commands that mark it are not done", what),
                });
            }
            if (const auto missing = std::ranges::find(state.writers, std::optional<std::uint64_t>{});
                missing != state.writers.end()) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    std::format("{}: mark {} has not been written", what, missing - state.writers.begin()),
                });
            }
        }

        auto readings = std::vector<std::uint64_t>(state.marks);
        if (const auto result = context.table.vkGetQueryPoolResults(
                context.handle, state.handle, 0, state.marks, readings.size() * sizeof(std::uint64_t),
                readings.data(), sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkGetQueryPoolResults", what));
        }

        {
            const auto lock = std::scoped_lock{context.mutex};
            context.table.vkResetQueryPool(context.handle, state.handle, 0, state.marks);
            std::ranges::fill(state.writers, std::nullopt);
        }

        const auto unused_bits = 64 - context.timestamp_bits;
        const auto period = double{context.limits.timestampPeriod};
        const auto first = readings.front();

        return readings | std::views::transform([&](std::uint64_t mark) -> std::chrono::nanoseconds {
                   const auto ticks = static_cast<std::int64_t>((mark - first) << unused_bits) >> unused_bits;
                   return std::chrono::nanoseconds{
                       static_cast<std::int64_t>(static_cast<double>(ticks) * period)};
               }) |
               std::ranges::to<std::vector>();
    }

    auto commands::mark(const vk::timer& timer, std::uint32_t index) -> void {
        if (!m_state) {
            return;
        }

        auto& self = *m_state;

        if (!self.outside("mark") || !self.usable(timer.m_state, "mark", "timer")) {
            return;
        }

        auto& target = *timer.m_state;
        const auto what = std::format("mark {} of {}", index, detail::quoted(target.name, "timer"));
        if (index >= target.marks) {
            self.fail(vk::error_code::invalid_argument, std::format("{}, which has {}", what, target.marks));
            return;
        }
        if (self.queue != 0 && self.queue != self.device->compute) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{}: the {} takes no marks", what, self.device->queues[self.queue]->name));
            return;
        }

        const auto mark = commands::state::mark{.timer = timer.m_state, .index = index};
        if (std::ranges::contains(self.marks, mark)) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{}: these commands mark it already", what));
            return;
        }

        self.add(what, {.target = "memory", .from = detail::earlier_work, .to = detail::later_work});
        self.flush(what);
        // RADV (Mesa 26.3) writes a timestamp at ALL_COMMANDS on the compute queue late, often after the next
        // dispatch too. The barrier above waits instead, and TOP_OF_PIPE is written right behind it.
        self.device->table.vkCmdWriteTimestamp2(self.pool.buffer, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                                                target.handle, index);
        self.marks.push_back(mark);
    }
} // namespace rei::gpu::vk
