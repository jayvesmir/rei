#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::vk::detail {
    namespace nodes = ml::detail::nodes;

    template <typename NodeType>
    concept value_node = std::same_as<NodeType, nodes::leaf> || std::same_as<NodeType, nodes::full>;

    template <typename NodeType>
    concept view_node = std::same_as<NodeType, nodes::broadcast> || std::same_as<NodeType, nodes::reshape> ||
                        std::same_as<NodeType, nodes::transpose> || std::same_as<NodeType, nodes::slice> ||
                        std::same_as<NodeType, nodes::detach>;

    struct choice {
        std::optional<std::string_view> kernel{};
        std::optional<ml::path> path{};
        std::uint32_t variant{};
        std::optional<std::uint32_t> lanes{};
        bool adds_in_parts{false};
    };

    using chosen = std::expected<detail::choice, rei::error>;

    struct link {
        std::size_t step;
        std::uint32_t word;
    };

    using chain = std::vector<detail::link>;

    struct tail_steps {
        std::vector<ml::array> replaced;
        std::optional<ml::array> factor{};
        std::optional<ml::array> addend{};
        std::optional<ml::detail::nodes::unary> function{};
    };

    struct step {
        std::vector<std::size_t> reads{};
        std::size_t readers{};
        std::size_t results{1};
        bool held{false};
        bool is_replaced{false};
        detail::choice choice{};
        std::optional<detail::tail_steps> tail{};
        std::optional<detail::chain> chain{};
    };

    struct plan {
        std::vector<ml::array> order{};
        ml::detail::places places{};
        std::vector<detail::step> steps{};

        [[nodiscard]] auto index_of(const ml::array& array) const -> std::size_t;
    };

    [[nodiscard]] auto plan_of(std::span<const ml::array> arrays) -> detail::plan;
} // namespace rei::ml::vk::detail
