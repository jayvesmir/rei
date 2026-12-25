#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/random.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace kernel = kernels::random;

        constexpr auto numbers_of_a_block = std::uint64_t{2};

        auto path_of(ml::dtype dtype) noexcept -> ml::path {
            switch (dtype) {
            case ml::dtype::float32:
                return ml::path::hardware;
            case ml::dtype::float64:
                return ml::path::converted;
            default:
                return ml::path::generic;
            }
        }

        auto digits_of(ml::dtype dtype) noexcept -> std::uint32_t {
            switch (dtype) {
            case ml::dtype::float16:
                return 11;
            case ml::dtype::bfloat16:
                return 8;
            default:
                return 24;
            }
        }

        auto draw(detail::recorder& recorder, const nodes::random& node, std::uint32_t digits,
                  const detail::tensor& result) -> detail::recorded {
            const auto constants = kernel::specializations{
                .chosen = std::to_underlying(node.distribution),
                .digits = digits,
            };
            const auto count = detail::elements(result.extents);
            const auto grid =
                detail::grid_of(detail::parts(count, numbers_of_a_block), kernel::local_size.width);

            return recorder.run(
                {
                    .kernel = "random",
                    .variant = std::to_underlying(kernel::variant::float32),
                    .constants = constants.values(),
                },
                kernel::arrays{.result = recorder.bind(result).range},
                kernel::constants{
                    .count = static_cast<std::uint32_t>(count),
                    .row = grid.row,
                    .key = node.key,
                },
                grid.groups, {}, result);
        }
    } // namespace

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::random& node,
                const ml::array& array) -> detail::chosen {
        const auto dtype = array.dtype();

        return detail::check_words(facts, dtype).transform([&] -> detail::choice {
            return {.path = path_of(dtype)};
        });
    }

    auto record(detail::recorder& recorder, const nodes::random& node,
                [[maybe_unused]] const detail::choice& choice,
                [[maybe_unused]] std::span<const detail::tensor> inputs, const detail::tensor& result)
        -> detail::recorded {
        const auto digits = digits_of(result.dtype);
        if (result.dtype == ml::dtype::float32) {
            return draw(recorder, node, digits, result);
        }

        const auto numbers = recorder.scratch(ml::dtype::float32, result.extents);
        if (!numbers) {
            return std::unexpected(numbers.error());
        }

        return draw(recorder, node, digits, *numbers).and_then([&] -> detail::recorded {
            return detail::convert(recorder, *numbers, result);
        });
    }
} // namespace rei::ml::vk::detail
