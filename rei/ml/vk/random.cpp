#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/convert.hpp"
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
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "random", kernel::variant::float32, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto count = detail::elements(result.extents);
            const auto grid =
                detail::grid_of(detail::parts(count, numbers_of_a_block), kernel::local_size.width);

            auto& pass = recorder.pass({}, result);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{.result = recorder.bind(result).range});
            pass.push_constants(kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .key = node.key,
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }
    } // namespace

    auto choose(const detail::facts& facts, [[maybe_unused]] const nodes::random& node,
                const ml::array& array) -> detail::chosen {
        const auto dtype = array.dtype();

        return detail::word_variant_of<kernels::convert::variant>(facts, dtype)
            .transform([&](auto) -> detail::choice { return {.path = path_of(dtype)}; });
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
