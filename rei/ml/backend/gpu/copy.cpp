#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <numeric>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/copy.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        namespace kernel = kernels::copy;

        struct walk {
            backend::extents extents;
            backend::extents onto;
            backend::extents from;
            std::uint64_t offsets;
            std::uint64_t word{1};
            std::uint64_t source_step{};
            std::uint64_t result_step{};
        };

        auto walk_over(const backend::tensor& source, const backend::tensor& result, bool is_padded) -> walk {
            const auto offsets = std::gcd(source.storage.offset, result.storage.offset);
            if (is_padded) {
                return {
                    .extents = source.extents,
                    .onto = result.storage.strides,
                    .from = source.storage.strides,
                    .offsets = offsets,
                };
            }

            const auto layout = backend::merged(std::array{result, source});
            return {
                .extents = layout.extents,
                .onto = layout.strides[0],
                .from = layout.strides[1],
                .offsets = offsets,
            };
        }

        auto divisor_of(const walk& walk, std::uint64_t most, std::size_t axes) -> std::uint64_t {
            auto divisor = std::gcd(most, walk.offsets);
            for (auto axis = 0uz; axis < axes; axis++) {
                divisor = std::gcd(divisor, std::gcd(walk.onto[axis], walk.from[axis]));
            }

            return divisor;
        }

        auto take_tiles(walk& walk, std::size_t run, std::uint64_t bits, kernel::specializations& constants)
            -> void {
            constexpr auto max_side = std::uint64_t{8};
            const auto last = walk.extents.size() - 1;
            const auto wide = std::gcd(max_side, walk.extents[run]);
            const auto tall = std::gcd(max_side, walk.extents[last]);
            walk.source_step = walk.from[last];
            walk.result_step = walk.onto[run];
            for (const auto& [axis, side] : {std::pair{run, wide}, std::pair{last, tall}}) {
                walk.extents[axis] /= side;
                walk.onto[axis] *= side;
                walk.from[axis] *= side;
            }

            const auto of_a_word = std::max(std::uint64_t{32} / bits, std::uint64_t{1});
            const auto steps = std::gcd(walk.source_step, walk.result_step);
            constants.wide = static_cast<std::uint32_t>(wide);
            constants.tall = static_cast<std::uint32_t>(tall);
            constants.unit =
                static_cast<std::uint32_t>(std::gcd(divisor_of(walk, of_a_word, walk.extents.size()), steps));
        }

        auto take_wider_words(walk& walk, std::uint64_t bits) -> void {
            const auto last = walk.extents.size() - 1;
            const auto word = divisor_of(walk, std::gcd(64 / bits, walk.extents[last]), last);
            if (word * bits < 32) {
                return;
            }

            walk.word = word;
            walk.extents[last] /= word;
            for (auto axis = 0uz; axis < last; axis++) {
                walk.onto[axis] /= word;
                walk.from[axis] /= word;
            }
        }
    } // namespace

    auto clear(backend::recorder& recorder, const backend::tensor& result) -> backend::recorded {
        auto cleared = result;
        cleared.extents = {backend::elements(result.extents)};
        cleared.storage.strides = {1};
        auto nothing = cleared;
        nothing.extents = {0};
        nothing.storage.strides = {0};

        return backend::copy(recorder, nothing, cleared);
    }

    auto copy(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result)
        -> backend::recorded {
        auto variant = backend::word_variant_of<kernel::variant>(recorder.facts(), source.dtype);
        if (!variant) {
            return std::unexpected(variant.error());
        }

        const auto is_padded = !std::ranges::equal(result.extents, source.extents, std::ranges::less_equal{});
        if (is_padded && result.storage.strides != backend::dense_strides(result.extents)) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                "a copy adds zeros around its source only in a result without gaps",
            });
        }

        auto walk = walk_over(source, result, is_padded);
        auto constants = kernel::specializations{
            .rank = static_cast<std::uint32_t>(walk.extents.size()),
            .padded = is_padded,
        };
        const auto bits = std::uint64_t{ml::bits(source.dtype)};
        const auto last = walk.extents.size() - 1;
        const auto run = static_cast<std::size_t>(std::ranges::find(walk.from, 1) - walk.from.begin());
        const auto writes_runs = !is_padded && walk.onto[last] == 1;
        if (writes_runs && run < last) {
            take_tiles(walk, run, bits, constants);
        } else if (writes_runs && run == last && bits < 32) {
            take_wider_words(walk, bits);
        }
        if (walk.word > 1) {
            variant = walk.word * bits == 64 ? kernel::variant::bits64 : kernel::variant::bits32;
        }

        const auto from = recorder.bind(source);
        const auto onto = recorder.bind(result);
        const auto loop = backend::loop_over(backend::elements(is_padded ? result.extents : walk.extents),
                                             kernel::local_size.width);

        return recorder.run(
            {.kernel = "copy", .variant = std::to_underlying(*variant), .constants = constants.values()},
            kernel::arrays{
                .source = from.range,
                .result = onto.range,
            },
            kernel::constants{
                .count = loop.count,
                .row = loop.row,
                .extents = backend::words(walk.extents),
                .source =
                    {
                        .offset = static_cast<std::uint32_t>(from.offset / walk.word),
                        .strides = backend::words(walk.from),
                    },
                .result =
                    {
                        .offset = static_cast<std::uint32_t>(onto.offset / walk.word),
                        .strides = backend::words(walk.onto),
                    },
                .source_step = static_cast<std::uint32_t>(walk.source_step),
                .result_step = static_cast<std::uint32_t>(walk.result_step),
            },
            loop.groups, {&source, 1}, result);
    }

    auto copied(backend::recorder& recorder, const backend::tensor& source, backend::extents extents)
        -> std::expected<backend::tensor, rei::error> {
        auto result = recorder.scratch(source.dtype, std::move(extents));
        if (result) {
            if (auto recorded = backend::copy(recorder, source, *result); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
        }

        return result;
    }

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::concatenate& node,
                const ml::array& array) -> backend::chosen {
        return backend::check_words(facts, array.dtype()).transform([] -> backend::choice { return {}; });
    }

    auto record(backend::recorder& recorder, const nodes::concatenate& node,
                [[maybe_unused]] const backend::choice& choice, std::span<const backend::tensor> inputs,
                const backend::tensor& result) -> backend::recorded {
        auto part = result;
        for (const auto& input : inputs) {
            part.extents = input.extents;
            if (auto copied = backend::copy(recorder, input, part); !copied) {
                return copied;
            }
            part.storage.offset += input.extents[node.axis] * result.storage.strides[node.axis];
        }

        return {};
    }
} // namespace rei::ml::backend
