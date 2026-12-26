#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace nodes = ml::detail::nodes;

    namespace neural {
        class program;
    } // namespace neural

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

    using chosen = std::expected<backend::choice, rei::error>;

    struct link {
        std::size_t step;
        std::uint32_t word;
    };

    using chain = std::vector<backend::link>;

    struct product {
        std::size_t step;
        bool is_turned;
    };

    using sum_of_products = std::vector<backend::product>;

    struct tail_steps {
        std::vector<ml::array> replaced;
        std::optional<ml::array> factor{};
        std::optional<ml::array> addend{};
        std::optional<ml::detail::nodes::unary> function{};
    };

    struct group {
        std::vector<std::size_t> steps{};
        std::vector<std::size_t> inputs{};
        std::vector<ml::array> constants{};
        std::string text{};
        std::string origins{};
        std::shared_ptr<const neural::program> program{};
    };

    struct step {
        std::vector<std::size_t> reads{};
        std::size_t readers{};
        std::size_t results{1};
        bool held{false};
        bool is_replaced{false};
        backend::choice choice{};
        std::optional<backend::tail_steps> tail{};
        std::optional<backend::chain> chain{};
        std::optional<backend::sum_of_products> sum{};
        std::optional<std::size_t> group{};

        [[nodiscard]] auto is_private_to(std::size_t others) const noexcept -> bool {
            return readers == others && !held;
        }
    };

    struct plan {
        std::vector<ml::array> order{};
        ml::detail::places places{};
        std::vector<backend::step> steps{};
        std::vector<backend::group> groups{};
        std::optional<ml::detail::claims> claims{};

        [[nodiscard]] auto index_of(const ml::array& array) const -> std::size_t;
    };

    struct read_step {
        std::size_t step;
        std::size_t readers;
    };

    auto add_reader(std::vector<backend::read_step>& reads, std::size_t step) -> void;
    [[nodiscard]] auto is_computed(const ml::detail::node& node) -> bool;
    [[nodiscard]] auto is_rectifier(const nodes::unary& node) noexcept -> bool;
    [[nodiscard]] auto plan_of(ml::detail::walk walk) -> backend::plan;
    [[nodiscard]] auto plan_of(std::span<const ml::array> arrays) -> backend::plan;
    [[nodiscard]] auto explained(const backend::plan& plan) -> std::vector<ml::engine_step>;
} // namespace rei::ml::backend
