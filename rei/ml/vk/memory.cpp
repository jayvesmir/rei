#include <algorithm>
#include <any>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    namespace {
        using ml::detail::operation;

        constexpr auto most_planned = 4096uz;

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
            std::unordered_map<VkBuffer, std::size_t> m_stored{};
            std::uint32_t m_pass{1};

            auto _add(detail::region region, const usage& usage) -> std::size_t {
                m_made.regions.push_back(std::move(region));
                m_usage.push_back(usage);

                return m_usage.size() - 1;
            }

            auto _put(std::size_t index, detail::place place) -> void {
                auto& usage = m_usage[place.region];
                usage.pending += m_plan.steps[index].readers;
                usage.lasts = usage.lasts || m_plan.steps[index].kept;
                m_made.places[index] = std::move(place);
            }

            auto _put_stored(std::size_t index, const detail::storage& stored) -> void {
                const auto [known, is_new] = m_stored.try_emplace(stored.buffer->handle(), m_usage.size());
                if (is_new) {
                    _add(
                        {
                            .size = stored.buffer->size(),
                            .buffer = stored.buffer,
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
                                .region = detail::region_of_constants,
                                .offset = m_made.constants.size() * 64 / ml::bits(array.dtype()),
                                .strides = detail::extents(array.shape().extents().size()),
                            });
                m_made.constants.push_back(number.bits);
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
                    return std::unexpected(
                        ml::detail::error_of(array, bytes.error().code(), bytes.error().detail()));
                }

                const auto region =
                    _add({.size = (*bytes + memory_unit - 1) / memory_unit * memory_unit}, usage);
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
                                        size_of(region) >= smallest_planned;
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
                if (!first || step.folded) {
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
                        (!there.given || there.size >= smallest_planned) &&
                        there.size <= 2 * std::max(bytes, memory_unit) &&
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
                    const auto is_shared = std::cmp_greater(region.buffer.use_count(), usage.owners + 1);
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

    auto byte_ranges::add(detail::byte_range range) -> void {
        const auto first = std::ranges::lower_bound(m_ranges, range.begin, {}, &byte_range::end);
        const auto last = std::ranges::upper_bound(m_ranges, range.end, {}, &byte_range::begin);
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
        const auto found = std::ranges::upper_bound(m_ranges, range.begin, {}, &byte_range::end);

        return found != m_ranges.end() && found->begin < range.end;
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

    // Greedy placement by size, by Yury Pisarchyk and Juhyun Lee (Efficient Memory Management for Deep
    // Neural Net Inference, 2020, https://arxiv.org/abs/2001.03288, section 5.2).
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
            const auto kept = operation::references_to(made.order[index]) > accounted;
            for (auto& result : results) {
                result.kept = kept;
            }
        }

        return made;
    }

    auto plan_memory(const detail::plan& plan, const detail::buffer_limits& limits)
        -> std::expected<detail::memory_plan, rei::error> {
        return planner{plan, limits}.make();
    }
} // namespace rei::ml::vk::detail
