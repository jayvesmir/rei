#include <optional>
#include <variant>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/folding.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace nodes = ml::detail::nodes;
        using ml::detail::operation;

        auto is_convolution(const ml::array& array) -> bool {
            const auto* const node = std::get_if<nodes::convolve>(&operation::of(array).node());

            return node != nullptr && node->target != nodes::role::second;
        }

        auto is_binary(const ml::array& array, nodes::binary wanted) -> bool {
            const auto* const node = std::get_if<nodes::binary>(&operation::of(array).node());

            return node != nullptr && *node == wanted;
        }

        auto is_one_a_channel(const ml::array& factor) -> bool {
            const auto& source = operation::of(factor);
            if (std::holds_alternative<nodes::full>(source.node())) {
                return true;
            }
            if (!std::holds_alternative<nodes::broadcast>(source.node()) || factor.evaluated()) {
                return false;
            }

            const auto& given = source.inputs().front().shape();
            const auto rank = given.extents().size();
            const auto channels = rank < 3 ? 1 : given.extents()[rank - 3];

            return given.elements() == channels;
        }

        auto up_to_the_factor(const ml::array& last, const detail::is_private& is_private)
            -> std::optional<detail::folded> {
            if (is_convolution(last)) {
                return detail::folded{};
            }
            if (!is_binary(last, nodes::binary::multiply)) {
                return std::nullopt;
            }

            const auto inputs = operation::of(last).inputs();
            for (const auto side : {0uz, 1uz}) {
                const auto& chain = inputs[side];
                const auto& factor = inputs[1 - side];
                if (is_convolution(chain) && is_private(chain) && is_one_a_channel(factor)) {
                    return detail::folded{.replaced = {chain}, .factor = factor};
                }
            }

            return std::nullopt;
        }

        auto up_to_the_addend(const ml::array& last, const detail::is_private& is_private)
            -> std::optional<detail::folded> {
            if (!is_binary(last, nodes::binary::add)) {
                return up_to_the_factor(last, is_private);
            }

            const auto inputs = operation::of(last).inputs();
            for (const auto side : {0uz, 1uz}) {
                const auto& chain = inputs[side];
                if (!is_private(chain)) {
                    continue;
                }
                if (auto found = up_to_the_factor(chain, is_private)) {
                    found->replaced.push_back(chain);
                    found->addend = inputs[1 - side];

                    return found;
                }
            }

            return std::nullopt;
        }
    } // namespace

    auto fold(const ml::array& last, const detail::is_private& is_private) -> std::optional<detail::folded> {
        if (is_convolution(last)) {
            return std::nullopt;
        }

        const auto& source = operation::of(last);
        const auto* const unary = std::get_if<nodes::unary>(&source.node());
        if (unary == nullptr) {
            return up_to_the_addend(last, is_private);
        }

        const auto& input = source.inputs().front();
        const auto is_rectifier =
            unary->function == nodes::function::relu || unary->function == nodes::function::leaky_relu;
        if (!is_rectifier || !is_private(input)) {
            return std::nullopt;
        }

        auto found = up_to_the_addend(input, is_private);
        if (found) {
            found->replaced.push_back(input);
            found->function = *unary;
        }

        return found;
    }
} // namespace rei::ml::vk::detail
