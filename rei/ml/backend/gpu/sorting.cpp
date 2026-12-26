#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/merge.hpp"
#include "rei/ml/backend/gpu/kernels/sort.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/orders.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        constexpr auto elements_of_a_piece = std::uint64_t{16};

        auto is_wide(ml::dtype dtype) noexcept -> bool {
            return ml::bits(dtype) == 64;
        }

        auto words_of_a_record(ml::dtype dtype) noexcept -> std::uint64_t {
            return is_wide(dtype) ? 3 : 2;
        }

        auto strides_line_by_line(std::span<const std::uint64_t> extents, std::size_t axis)
            -> backend::extents {
            auto strides = backend::extents(extents.size());
            auto stride = extents[axis];
            for (auto each = extents.size(); each > 0; each--) {
                if (each - 1 != axis) {
                    strides[each - 1] = stride;
                    stride *= extents[each - 1];
                }
            }
            strides[axis] = 1;

            return strides;
        }

        auto sort_pieces(backend::recorder& recorder, const backend::choice& choice,
                         const backend::tensor& source, std::size_t axis, const backend::tensor& records)
            -> backend::recorded {
            namespace kernel = kernels::sort;

            const auto length = source.extents[axis];
            auto pieces = source;
            pieces.extents[axis] = backend::parts(length, elements_of_a_piece);
            pieces.storage.strides[axis] *= elements_of_a_piece;
            auto lines = pieces;
            lines.storage.strides = strides_line_by_line(source.extents, axis);
            lines.storage.strides[axis] = elements_of_a_piece;

            const auto layout = backend::merged(std::array{pieces, lines});
            const auto order = backend::order_of(source.dtype);
            const auto behind_the_top = is_wide(source.dtype) ? 32U : 0U;
            const auto constants = kernel::specializations{
                .rank = layout.rank(),
                .order = std::to_underlying(order.ordering),
                .sign_bit = static_cast<std::uint32_t>(order.sign >> behind_the_top),
                .infinity = static_cast<std::uint32_t>(order.infinity >> behind_the_top),
                .is_wide = is_wide(source.dtype),
            };

            const auto from = recorder.bind(source);
            const auto loop = backend::loop_over(backend::elements(pieces.extents), kernel::local_size.width);

            return recorder.run(
                {.kernel = "sort", .variant = choice.variant, .constants = constants.values()},
                kernel::arrays{
                    .source = from.range,
                    .result = recorder.bind(records).range,
                },
                kernel::constants{
                    .count = loop.count,
                    .row = loop.row,
                    .length = static_cast<std::uint32_t>(length),
                    .stride = static_cast<std::uint32_t>(source.storage.strides[axis]),
                    .extents = backend::words(layout.extents),
                    .source = {.offset = from.offset, .strides = backend::words(layout.strides[0])},
                    .records = {.offset = 0, .strides = backend::words(layout.strides[1])},
                },
                loop.groups, {&source, 1}, records);
        }

        auto merge_runs(backend::recorder& recorder, ml::dtype dtype, std::uint64_t length, std::uint64_t run,
                        const backend::tensor& source, const backend::tensor& result) -> backend::recorded {
            namespace kernel = kernels::merge;

            const auto lines = source.extents[0] / words_of_a_record(dtype) / length;
            const auto pieces = backend::parts(length, elements_of_a_piece);
            const auto constants = kernel::specializations{.is_wide = is_wide(dtype)};
            const auto loop = backend::loop_over(lines * pieces, kernel::local_size.width);

            return recorder.run(
                {
                    .kernel = "merge",
                    .variant = std::to_underlying(kernel::variant::records),
                    .constants = constants.values(),
                },
                kernel::arrays{
                    .source = recorder.bind(source).range,
                    .result = recorder.bind(result).range,
                },
                kernel::constants{
                    .count = loop.count,
                    .row = loop.row,
                    .length = static_cast<std::uint32_t>(length),
                    .pieces = static_cast<std::uint32_t>(pieces),
                    .run = static_cast<std::uint32_t>(run),
                },
                loop.groups, {&source, 1}, result);
        }
    } // namespace

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::argsort& node,
                const ml::array& array) -> backend::chosen {
        const auto& value = ml::detail::operation::of(array).inputs().front();
        if (*value.shape().elements() * words_of_a_record(value.dtype()) >
            std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel orders {} elements at most",
                            std::numeric_limits<std::uint32_t>::max() / words_of_a_record(value.dtype())),
            });
        }

        return backend::word_variant_of<kernels::sort::variant>(facts, value.dtype())
            .transform([](kernels::sort::variant variant) -> backend::choice {
                return {.path = ml::path::generic, .variant = std::to_underlying(variant)};
            });
    }

    auto record(backend::recorder& recorder, const nodes::argsort& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        const auto& source = inputs.front();
        const auto length = source.extents[node.axis];
        const auto words = words_of_a_record(source.dtype);
        const auto room = backend::extents{backend::elements(source.extents) * words};
        auto records = recorder.scratch(result.dtype, room);
        if (!records) {
            return std::unexpected(std::move(records).error());
        }
        if (auto sorted = sort_pieces(recorder, choice, source, node.axis, *records); !sorted) {
            return sorted;
        }

        auto spare = std::expected<backend::tensor, rei::error>{*records};
        if (length > elements_of_a_piece) {
            spare = recorder.scratch(result.dtype, room);
            if (!spare) {
                return std::unexpected(std::move(spare).error());
            }
        }
        for (auto run = elements_of_a_piece; run < length; run *= 2) {
            if (auto merged = merge_runs(recorder, source.dtype, length, run, *records, *spare); !merged) {
                return merged;
            }
            std::swap(records, spare);
        }

        auto places = *records;
        places.extents = result.extents;
        places.storage.offset += words - 1;
        places.storage.strides = strides_line_by_line(result.extents, node.axis);
        for (auto& stride : places.storage.strides) {
            stride *= words;
        }

        return backend::copy(recorder, places, result);
    }
} // namespace rei::ml::backend
