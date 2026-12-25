#include <algorithm>
#include <any>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/recording.hpp"

namespace rei::ml::vk::detail {
    namespace {
        using ml::detail::operation;

        constexpr auto most_planned = 4096uz;
        constexpr auto idle_evaluations = std::uint64_t{4};

        struct usage {
            std::size_t pending{};
            std::size_t owners{};
            std::uint32_t first{};
            std::uint32_t written{};
            std::uint32_t read{};
            bool lasts{false};
            bool is_result{false};
        };

        auto reshaped(const detail::tensor& source, std::span<const std::uint64_t> extents)
            -> std::optional<detail::extents> {
            const auto layout = detail::merged({&source, 1});
            auto strides = detail::extents(extents.size());
            auto block = layout.extents.size();
            auto stride = std::uint64_t{};
            auto left = std::uint64_t{1};

            for (auto axis = extents.size(); axis > 0; axis--) {
                const auto extent = extents[axis - 1];
                if (extent == 1) {
                    continue;
                }
                if (left == 1) {
                    block--;
                    stride = layout.strides.front()[block];
                    left = layout.extents[block];
                }
                if (left % extent != 0) {
                    return std::nullopt;
                }

                strides[axis - 1] = stride;
                stride *= extent;
                left /= extent;
            }

            return strides;
        }

        template <detail::view_node NodeType>
        auto viewed(const NodeType& node, const detail::tensor& source,
                    std::span<const std::uint64_t> extents) -> std::optional<detail::extents> {
            if constexpr (std::same_as<NodeType, nodes::transpose>) {
                return node.order | std::views::transform([&](std::uint32_t axis) -> std::uint64_t {
                           return source.storage.strides[axis];
                       }) |
                       std::ranges::to<detail::extents>();
            } else if constexpr (std::same_as<NodeType, nodes::broadcast>) {
                auto strides = detail::extents(extents.size());
                const auto added = extents.size() - source.extents.size();
                for (auto axis = 0uz; axis < source.extents.size(); axis++) {
                    if (source.extents[axis] == extents[added + axis]) {
                        strides[added + axis] = source.storage.strides[axis];
                    }
                }

                return strides;
            } else if constexpr (std::same_as<NodeType, nodes::slice>) {
                return source.storage.strides;
            } else {
                return reshaped(source, extents);
            }
        }

        auto first_replaceable(const ml::detail::node& node) -> std::optional<std::size_t> {
            if (std::holds_alternative<nodes::unary>(node) || std::holds_alternative<nodes::binary>(node)) {
                return 0;
            }
            if (std::holds_alternative<nodes::select>(node)) {
                return 1;
            }

            return std::nullopt;
        }

        class planner {
          private:
            const detail::plan& m_plan;
            detail::buffer_limits m_limits;
            detail::memory_plan m_made{};
            std::vector<usage> m_usage{};
            std::unordered_map<std::uintptr_t, std::size_t> m_stored{};
            std::uint32_t m_pass{1};

            auto _add(detail::region region, const usage& usage) -> std::size_t {
                m_made.regions.push_back(std::move(region));
                m_usage.push_back(usage);

                return m_usage.size() - 1;
            }

            auto _put(std::size_t index, detail::place place) -> void {
                auto& usage = m_usage[place.region];
                usage.pending += m_plan.steps[index].readers;
                usage.lasts = usage.lasts || m_plan.steps[index].held;
                m_made.places[index] = std::move(place);
            }

            auto _put_stored(std::size_t index, const detail::storage& stored) -> void {
                const auto [known, is_new] = m_stored.try_emplace(stored.memory.handle, m_usage.size());
                if (is_new) {
                    _add(
                        {
                            .size = stored.memory.size,
                            .memory = stored.memory,
                            .given = true,
                            .wrapped = stored.wrapped,
                        },
                        {.lasts = stored.wrapped});
                }

                m_usage[known->second].owners++;
                _put(index, {.region = known->second, .offset = stored.offset, .strides = stored.strides});
            }

            auto _put_number(std::size_t index, const nodes::full& number) -> void {
                const auto& array = m_plan.order[index];
                _put(index, {
                                .region = detail::region_of_numbers,
                                .offset = m_made.numbers.size() * 64 / ml::bits(array.dtype()),
                                .strides = detail::extents(array.shape().extents().size()),
                            });
                m_made.numbers.push_back(number.bits);
            }

            auto _put_given(std::size_t index) -> detail::recorded {
                const auto& array = m_plan.order[index];
                const auto& value = operation::output_of(array).value;
                const auto* const number = std::get_if<nodes::full>(&operation::of(array).node());
                if (const auto* const stored = std::any_cast<detail::storage>(&value)) {
                    _put_stored(index, *stored);
                } else if (number != nullptr) {
                    _put_number(index, *number);
                } else if (value.has_value() && m_plan.steps[index].readers > 0) {
                    return _put_apart(index, {});
                }

                return {};
            }

            auto _put_apart(std::size_t index, const usage& usage) -> detail::recorded {
                const auto& array = m_plan.order[index];
                const auto bytes = detail::bytes_of(array.dtype(), array.shape().extents(), m_limits.bound);
                if (!bytes) {
                    return std::unexpected(ml::detail::error_of(array, bytes.error()));
                }

                const auto region = _add({.size = detail::rounded_up(*bytes, detail::memory_unit)}, usage);
                _put(index, {.region = region, .strides = detail::dense_strides(array.shape().extents())});

                return {};
            }

            auto _put_view(std::size_t index) -> bool {
                const auto& array = m_plan.order[index];

                return std::visit(
                    [&]<typename NodeType>(const NodeType& node) -> bool {
                        if constexpr (detail::view_node<NodeType>) {
                            const auto source = m_plan.steps[index].reads.front();
                            auto strides = viewed(node, _tensor(source), array.shape().extents());
                            if (!strides) {
                                return false;
                            }

                            auto place = *m_made.places[source];
                            place.strides = std::move(*strides);
                            if constexpr (std::same_as<NodeType, nodes::slice>) {
                                place.offset += node.begin * place.strides[node.axis];
                            }
                            m_usage[place.region].pending--;
                            _put(index, std::move(place));

                            return true;
                        } else {
                            return false;
                        }
                    },
                    operation::of(array).node());
            }

            auto _put_results(std::size_t index) -> detail::recorded {
                const auto& array = m_plan.order[index];
                const auto& reads = m_plan.steps[index].reads;
                if (std::ranges::any_of(reads, [&](std::size_t read) -> bool {
                        return m_usage[_region_of(read)].written == m_pass;
                    })) {
                    m_pass++;
                }

                const auto replaced = _replaced_by(index);
                for (const auto read : reads) {
                    auto& usage = m_usage[_region_of(read)];
                    usage.pending--;
                    usage.read = m_pass;
                }

                const auto results = std::views::iota(index, index + m_plan.steps[index].results);
                if (replaced) {
                    m_usage[*replaced].written = m_pass;
                    _put(index,
                         {.region = *replaced, .strides = detail::dense_strides(array.shape().extents())});
                } else {
                    const auto fresh = usage{.first = m_pass, .written = m_pass, .is_result = true};
                    for (const auto result : results) {
                        if (auto put = _put_apart(result, fresh); !put) {
                            return put;
                        }
                    }
                }
                m_made.computed.push_back(index);
                m_made.passes.push_back(m_pass);

                auto touched = reads;
                touched.append_range(results);
                for (const auto each : touched) {
                    const auto region = _region_of(each);
                    if (m_usage[region].pending == 0 && !m_usage[region].lasts) {
                        m_made.regions[region].freed_after = index;
                    }
                }

                return {};
            }

            auto _plan_workspace() -> void {
                const auto size_of = [&](std::size_t region) -> std::uint64_t {
                    return m_made.regions[region].size;
                };
                auto large = std::views::iota(0uz, m_usage.size()) |
                             std::views::filter([&](std::size_t region) -> bool {
                                 return m_usage[region].is_result && !m_usage[region].lasts &&
                                        size_of(region) >= detail::smallest_planned;
                             }) |
                             std::ranges::to<std::vector>();
                if (large.size() > most_planned) {
                    std::ranges::nth_element(large, large.begin() + most_planned, std::ranges::greater{},
                                             size_of);
                    large.resize(most_planned);
                }

                const auto claims = large | std::views::transform([&](std::size_t region) -> detail::claim {
                                        const auto& usage = m_usage[region];
                                        return {
                                            .size = size_of(region),
                                            .first = usage.first,
                                            .last = std::max(usage.written, usage.read),
                                        };
                                    }) |
                                    std::ranges::to<std::vector>();
                const auto placement = detail::placed(claims, m_limits.allocated);
                for (const auto& [region, offset, claim] :
                     std::views::zip(large, placement.offsets, claims)) {
                    m_made.regions[region].planned_at = offset;
                    m_made.taken.push_back({.begin = offset, .claim = claim});
                }
                std::ranges::sort(m_made.taken, {}, &detail::taken::begin);
                m_made.workspace = placement.size;
            }

            [[nodiscard]] auto _replaced_by(std::size_t index) const -> std::optional<std::size_t> {
                const auto& array = m_plan.order[index];
                const auto& step = m_plan.steps[index];
                const auto first =
                    step.chain ? std::optional{0uz} : first_replaceable(operation::of(array).node());
                if (!first || step.tail) {
                    return std::nullopt;
                }

                const auto bytes = *array.shape().elements() * ml::bits(array.dtype()) / 8;
                for (const auto read : step.reads | std::views::drop(*first)) {
                    const auto region = _region_of(read);
                    const auto& there = m_made.regions[region];
                    const auto lies_there = [&](std::size_t each) -> bool {
                        return _region_of(each) == region;
                    };
                    const auto fits = [&](std::size_t each) -> bool {
                        return !lies_there(each) || _lies_like(each, array);
                    };
                    const auto& usage = m_usage[region];
                    const auto reads = std::ranges::count_if(step.reads, lies_there);

                    if (!usage.lasts && reads == 1 && usage.pending == 1 && usage.read != m_pass &&
                        (!there.given || there.size >= detail::smallest_planned) &&
                        there.size <= 2 * std::max(bytes, detail::memory_unit) &&
                        std::ranges::none_of(step.reads | std::views::take(*first), lies_there) &&
                        std::ranges::all_of(step.reads, fits)) {
                        return region;
                    }
                }

                return std::nullopt;
            }

            [[nodiscard]] auto _lies_like(std::size_t index, const ml::array& result) const -> bool {
                const auto& array = m_plan.order[index];

                return m_made.places[index]->offset == 0 && array.dtype() == result.dtype() &&
                       array.shape() == result.shape() && detail::contiguous(_tensor(index));
            }

            [[nodiscard]] auto _region_of(std::size_t index) const -> std::size_t {
                return m_made.places[index]->region;
            }

            [[nodiscard]] auto _tensor(std::size_t index) const -> detail::tensor {
                const auto& array = m_plan.order[index];

                return {
                    .dtype = array.dtype(),
                    .extents = std::ranges::to<detail::extents>(array.shape().extents()),
                    .storage = {.strides = m_made.places[index]->strides},
                };
            }

          public:
            planner(const detail::plan& plan, const detail::buffer_limits& limits)
                : m_plan(plan), m_limits(limits) {
                m_made.places.resize(plan.order.size());
                _add({}, {.lasts = true});
            }

            auto make() -> std::expected<detail::memory_plan, rei::error> {
                const auto indexes = std::views::iota(0uz, m_plan.order.size());
                for (const auto index : indexes) {
                    if (auto put = _put_given(index); !put) {
                        return std::unexpected(std::move(put).error());
                    }
                }
                for (const auto& [region, usage] : std::views::zip(m_made.regions, m_usage)) {
                    const auto is_shared =
                        std::cmp_greater(region.memory.owner.use_count(), usage.owners + 1);
                    usage.lasts = usage.lasts || is_shared;
                }
                for (const auto index : indexes) {
                    if (m_made.places[index] || m_plan.steps[index].is_replaced ||
                        m_plan.order[index].evaluated() || _put_view(index)) {
                        continue;
                    }
                    if (auto put = _put_results(index); !put) {
                        return std::unexpected(std::move(put).error());
                    }
                }
                _plan_workspace();

                return std::move(m_made);
            }
        };
    } // namespace

    struct buffer_pool::lease {
        std::weak_ptr<detail::buffer_pool> home;
        detail::memory memory;
        buffer_pool::shelf shelf;
        std::uint64_t needed_in;

        ~lease() {
            if (const auto owner = home.lock()) {
                owner->_take_back(*this);
            }
        }
    };

    buffer_pool::buffer_pool(gpu::vk::device device, std::string_view name,
                             std::optional<std::uint64_t> limit)
        : m_device(std::move(device)), m_name(name.empty() ? "array" : std::format("{} array", name)),
          m_block(detail::limits_of(m_device).allocated), m_limit(limit) {}

    auto buffer_pool::_lend(std::uint64_t size, buffer_pool::shelf shelf)
        -> std::expected<std::shared_ptr<buffer_pool::lease>, rei::error> {
        const auto is_workspace = shelf == buffer_pool::shelf::workspaces;
        const auto holds_numbers = shelf == buffer_pool::shelf::numbers;
        auto lock = std::unique_lock{m_mutex};

        auto& spares = m_spare[shelf];
        for (auto each = spares.lower_bound(size); each != spares.end(); each++) {
            auto& [held, spare] = *each;
            const auto is_half_empty = held > 2 * size;
            if (is_half_empty && !is_workspace) {
                break;
            }
            if ((holds_numbers && spare.submission > m_finished) ||
                (spare.held_until && !m_device.done(*spare.held_until))) {
                continue;
            }

            auto lease =
                std::make_shared<buffer_pool::lease>(weak_from_this(), std::move(spare.memory), shelf,
                                                     is_half_empty ? spare.evaluation : m_evaluation);
            m_memory.spare -= held;
            m_memory.used += held;
            spares.erase(each);

            return lease;
        }
        if (is_workspace) {
            lock.unlock();
            trim();
            lock.lock();
        }

        const auto held = m_memory.used + m_memory.spare;
        if (m_limit && held + size > *m_limit) {
            return std::unexpected(rei::error{
                gpu::vk::error_code::out_of_memory,
                std::format("{} bytes more are needed, the engine holds {}, {} of them spare, and "
                            "engine_options::memory_limit is {}",
                            size, held, m_memory.spare, *m_limit),
            });
        }
        lock.unlock();

        auto buffer = gpu::vk::buffer::make(
            m_device, {
                          .size = size,
                          .usage = gpu::vk::buffer_usage::storage_buffer |
                                   gpu::vk::buffer_usage::transfer_dst | gpu::vk::buffer_usage::transfer_src,
                          .host = holds_numbers ? gpu::vk::host_access::write : gpu::vk::host_access::none,
                          .name = m_name,
                      });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        lock.lock();
        m_memory.used += size;
        m_memory.peak = std::max(m_memory.peak, m_memory.used + m_memory.spare);

        return std::make_shared<buffer_pool::lease>(
            weak_from_this(), detail::memory_of(std::make_shared<gpu::vk::buffer>(std::move(*buffer))), shelf,
            m_evaluation);
    }

    auto buffer_pool::_memory_of(const std::shared_ptr<buffer_pool::lease>& lease) -> detail::memory {
        const auto& [owner, handle, size] = lease->memory;
        return {
            .owner = std::shared_ptr<const void>{lease, owner.get()},
            .handle = handle,
            .size = size,
        };
    }

    auto buffer_pool::_take_back(buffer_pool::lease& lease) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.extract(lease.memory.handle);
        const auto size = lease.memory.size;

        m_memory.used -= size;
        m_memory.spare += size;
        m_returned.push_back({
            .memory = std::move(lease.memory),
            .shelf = lease.shelf,
            .submission = m_submitted,
            .evaluation = lease.shelf == buffer_pool::shelf::workspaces ? lease.needed_in : m_evaluation,
            .held_until = held ? std::optional{held.mapped().until} : std::nullopt,
        });
    }

    auto buffer_pool::lend(std::uint64_t size) -> std::expected<detail::memory, rei::error> {
        return _lend(detail::rounded_up(size, detail::memory_unit), buffer_pool::shelf::arrays)
            .transform(&buffer_pool::_memory_of);
    }

    auto buffer_pool::lend(std::span<const std::byte> content) -> std::expected<detail::memory, rei::error> {
        return _lend(detail::rounded_up(content.size(), detail::memory_unit), buffer_pool::shelf::numbers)
            .transform(&buffer_pool::_memory_of)
            .and_then([&](detail::memory memory) -> std::expected<detail::memory, rei::error> {
                return detail::write(memory, content).transform([&] -> detail::memory {
                    return std::move(memory);
                });
            });
    }

    auto buffer_pool::workspace(std::uint64_t size)
        -> std::expected<std::vector<detail::memory>, rei::error> {
        auto blocks = std::vector<detail::memory>{};
        for (auto begin = std::uint64_t{}; begin < size; begin += m_block) {
            const auto lease = _lend(std::min(size - begin, m_block), buffer_pool::shelf::workspaces);
            if (!lease) {
                return std::unexpected(lease.error());
            }
            blocks.push_back(_memory_of(*lease));
        }

        return blocks;
    }

    auto buffer_pool::hold(const detail::memory& memory, gpu::vk::ticket until) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_held.insert_or_assign(memory.handle, buffer_pool::hold_on_memory{.until = until});
    }

    auto buffer_pool::arrives(const detail::memory& memory, gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_arrivals++;
        m_held.insert_or_assign(memory.handle,
                                buffer_pool::hold_on_memory{.until = ticket, .arrival = m_arrivals});
    }

    auto buffer_pool::next_evaluation() -> void {
        next_pass();
        const auto lock = std::scoped_lock{m_mutex};

        m_evaluation++;
        for (auto& spares : m_spare | std::views::values) {
            std::erase_if(spares, [&](const auto& each) -> bool {
                const auto& [size, spare] = each;
                const auto idle = m_evaluation - spare.evaluation > idle_evaluations;
                m_memory.spare -= idle ? size : 0;

                return idle;
            });
        }
    }

    auto buffer_pool::next_pass() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        for (auto& each : m_returned) {
            const auto size = each.memory.size;
            auto& spares = m_spare[each.shelf];
            spares.emplace_hint(spares.lower_bound(size), size, std::move(each));
        }
        m_returned.clear();
    }

    auto buffer_pool::submitted(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_submitted = ticket.value;
    }

    auto buffer_pool::finished(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_finished = std::max(m_finished, ticket.value);
    }

    auto buffer_pool::block() const noexcept -> std::uint64_t {
        return m_block;
    }

    auto buffer_pool::is_held(const detail::memory& memory) const -> bool {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(memory.handle);

        return held != m_held.end() && !m_device.done(held->second.until);
    }

    auto buffer_pool::arrival_of(const detail::memory& memory) const -> std::optional<detail::arrival> {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(memory.handle);
        if (held == m_held.end() || !held->second.arrival) {
            return std::nullopt;
        }

        return detail::arrival{.number = *held->second.arrival, .ticket = held->second.until};
    }

    auto buffer_pool::memory() const -> ml::engine_memory {
        const auto lock = std::scoped_lock{m_mutex};
        return m_memory;
    }

    auto buffer_pool::trim() -> void {
        {
            const auto lock = std::scoped_lock{m_mutex};
            m_spare.clear();
            m_returned.clear();
            m_memory.spare = 0;
        }

        m_device.collect();
    }

    auto byte_ranges::add(detail::byte_range range) -> void {
        const auto first = std::ranges::lower_bound(m_ranges, range.begin, {}, &detail::byte_range::end);
        const auto last = std::ranges::upper_bound(m_ranges, range.end, {}, &detail::byte_range::begin);
        if (first == last) {
            m_ranges.insert(first, range);
            return;
        }

        *first = {
            .begin = std::min(first->begin, range.begin),
            .end = std::max(std::prev(last)->end, range.end),
        };
        m_ranges.erase(std::next(first), last);
    }

    auto byte_ranges::clear() noexcept -> void {
        m_ranges.clear();
    }

    auto byte_ranges::meets(detail::byte_range range) const noexcept -> bool {
        const auto found = std::ranges::upper_bound(m_ranges, range.begin, {}, &detail::byte_range::end);

        return found != m_ranges.end() && found->begin < range.end;
    }

    auto limits_of(const gpu::vk::device& device) -> detail::buffer_limits {
        auto maintenance = VkPhysicalDeviceMaintenance4Properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
        };
        auto vulkan_11 = VkPhysicalDeviceVulkan11Properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
            .pNext = &maintenance,
        };
        auto properties = VkPhysicalDeviceProperties2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &vulkan_11,
        };
        device.instance().raw().vkGetPhysicalDeviceProperties2(device.physical().handle, &properties);

        const auto largest = std::min(vulkan_11.maxMemoryAllocationSize, maintenance.maxBufferSize);
        const auto bound =
            std::min(largest, VkDeviceSize{properties.properties.limits.maxStorageBufferRange});

        return {
            .bound = bound / detail::memory_unit * detail::memory_unit,
            .allocated = largest / detail::memory_unit * detail::memory_unit,
        };
    }

    auto lowest_free(std::span<const detail::taken> places, const detail::claim& claim, std::uint64_t block)
        -> std::uint64_t {
        const auto& [size, first, last] = claim;
        const auto within_a_block = [&](std::uint64_t begin) -> std::uint64_t {
            return (begin % block) + size > block ? ((begin / block) + 1) * block : begin;
        };

        auto begin = std::uint64_t{};
        for (const auto& [start, other] : places) {
            if (other.first > last || first > other.last) {
                continue;
            }
            if (start >= begin + size) {
                break;
            }
            begin = within_a_block(std::max(begin, start + other.size));
        }

        return begin;
    }

    auto take(std::vector<detail::taken>& places, const detail::taken& place) -> void {
        places.insert(std::ranges::upper_bound(places, place.begin, {}, &detail::taken::begin), place);
    }

    // Greedy placement by size, by Y. Pisarchyk and J. Lee ("Efficient Memory Management for Deep Neural
    // Net Inference", 2020, section 5.2, https://arxiv.org/abs/2001.03288).
    auto placed(std::span<const detail::claim> claims, std::uint64_t block) -> detail::placement {
        auto order = std::views::iota(0uz, claims.size()) | std::ranges::to<std::vector>();
        std::ranges::stable_sort(order, std::ranges::greater{},
                                 [&](std::size_t index) -> std::uint64_t { return claims[index].size; });

        auto result = detail::placement{.offsets = std::vector<std::uint64_t>(claims.size())};
        auto places = std::vector<detail::taken>{};
        for (const auto index : order) {
            const auto begin = detail::lowest_free(places, claims[index], block);
            detail::take(places, {.begin = begin, .claim = claims[index]});
            result.offsets[index] = begin;
            result.size = std::max(result.size, begin + claims[index].size);
        }

        return result;
    }

    auto plan::index_of(const ml::array& array) const -> std::size_t {
        return *places.find(operation::id_of(array));
    }

    auto plan_of(std::span<const ml::array> arrays) -> detail::plan {
        auto [order, places] = ml::detail::walk_from(arrays);
        auto made = detail::plan{.order = std::move(order), .places = std::move(places)};
        made.steps.resize(made.order.size());

        for (const auto& [array, step] : std::views::zip(made.order, made.steps)) {
            if (std::holds_alternative<nodes::kernel>(operation::of(array).node())) {
                const auto results = operation::results_of(array);
                const auto is_first = operation::id_of(results.front()) == operation::id_of(array);
                step.results = is_first ? results.size() : 0;
            }
            if (step.results == 0) {
                continue;
            }
            for (const auto& input : operation::of(array).inputs()) {
                step.reads.push_back(made.index_of(input));
                made.steps[step.reads.back()].readers++;
            }
        }
        for (auto index = 0uz; index < made.order.size(); index++) {
            const auto results = std::span{made.steps}.subspan(index, made.steps[index].results);
            const auto accounted = std::ranges::fold_left(
                results | std::views::transform(&detail::step::readers), results.size(), std::plus{});
            const auto held = operation::references_to(made.order[index]) > accounted;
            for (auto& result : results) {
                result.held = held;
            }
        }

        return made;
    }

    auto plan_memory(const detail::plan& plan, const detail::buffer_limits& limits)
        -> std::expected<detail::memory_plan, rei::error> {
        return planner{plan, limits}.make();
    }
} // namespace rei::ml::vk::detail
