#pragma once

#include <any>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::detail {
    inline constexpr auto max_rank = 8uz;

    namespace nodes {
        enum class function : std::uint8_t {
            exp,
            log,
            sqrt,
            reciprocal,
            tanh,
            sigmoid,
            relu,
            leaky_relu,
            absolute,
            sin,
            cos,
            floor,
            round,
            erf,
        };
        enum class binary : std::uint8_t { add, subtract, multiply, divide, maximum, minimum, power };
        enum class comparison : std::uint8_t { equal, not_equal, less, less_equal };
        enum class reduction : std::uint8_t { sum, max };
        enum class role : std::uint8_t { result, first, second };
        enum class distribution : std::uint8_t { uniform, normal };

        struct leaf {};
        struct full {
            std::uint64_t bits;
        };
        struct random {
            nodes::distribution distribution;
            std::array<std::uint32_t, 2> key;
        };
        struct unary {
            nodes::function function;
            ml::precision precision{ml::precision::full};
            double parameter{};
        };
        struct select {};
        struct convert {};
        struct reduce {
            nodes::reduction kind;
            std::vector<std::uint32_t> axes;
        };
        struct matmul {
            bool is_slope{false};
        };
        struct convolve {
            nodes::role target;
            ml::convolution_options options;
            bool is_slope{false};
        };
        struct max_pool {
            nodes::role target;
            std::array<std::uint32_t, 2> window;
            std::array<std::uint32_t, 2> stride;
            std::array<std::uint32_t, 2> padding;
        };
        struct resize {
            nodes::role target;
        };
        struct sample {
            nodes::role target;
        };
        struct take {
            nodes::role target;
            bool is_checked{false};
        };
        struct argsort {
            std::uint32_t axis;
        };
        struct arrange {
            std::uint32_t axis;
        };
        struct broadcast {};
        struct reshape {};
        struct transpose {
            std::vector<std::uint32_t> order;
        };
        struct slice {
            std::uint32_t axis;
            std::uint64_t begin;
        };
        struct concatenate {
            std::uint32_t axis;
        };
        struct detach {};
        struct kernel {
            std::shared_ptr<const ml::kernel> kernel;
            std::vector<std::size_t> zeroed;
        };
    } // namespace nodes

    using node =
        std::variant<nodes::leaf, nodes::full, nodes::random, nodes::unary, nodes::binary, nodes::comparison,
                     nodes::select, nodes::convert, nodes::reduce, nodes::matmul, nodes::convolve,
                     nodes::max_pool, nodes::resize, nodes::sample, nodes::take, nodes::argsort,
                     nodes::arrange, nodes::broadcast, nodes::reshape, nodes::transpose, nodes::slice,
                     nodes::concatenate, nodes::detach, nodes::kernel>;

    using given_tensor = std::shared_ptr<ml::tensor>;

    struct output {
        ml::dtype dtype{ml::dtype::float32};
        ml::shape shape{};
        std::any value{};
    };

    class operation {
      private:
        std::uint64_t m_id;
        detail::node m_node;
        std::vector<ml::array> m_inputs;
        detail::output m_first_output;
        std::vector<detail::output> m_more_outputs{};
        std::optional<rei::error> m_error;
        std::source_location m_location;
        bool m_let_go{false};
        std::atomic<std::uint64_t> m_users{};

      public:
        operation(detail::node node, std::vector<ml::array> inputs, detail::output output,
                  std::source_location location) noexcept;
        operation(detail::node node, std::vector<ml::array> inputs, std::vector<detail::output> outputs,
                  std::source_location location);
        explicit operation(rei::error error);
        operation(const operation&) = delete;
        auto operator=(const operation&) -> operation& = delete;
        ~operation();

        static auto make(detail::node node, std::vector<ml::array> inputs, ml::dtype dtype, ml::shape shape,
                         std::source_location location) -> ml::array;
        static auto make(detail::node node, std::vector<ml::array> inputs,
                         std::vector<detail::output> outputs, std::source_location location)
            -> std::vector<ml::array>;
        static auto failed(rei::error error) -> ml::array;
        static auto failed(const rei::error& error, std::source_location location) -> ml::array;

        [[nodiscard]] static auto of(const ml::array& array) noexcept -> detail::operation& {
            return *array.m_source;
        }
        [[nodiscard]] static auto output_of(const ml::array& array) noexcept -> detail::output& {
            auto& source = *array.m_source;
            return array.m_output == 0 ? source.m_first_output : source.m_more_outputs[array.m_output - 1];
        }
        [[nodiscard]] static auto id_of(const ml::array& array) noexcept -> std::uint64_t {
            return array.m_source->m_id + array.m_output;
        }
        [[nodiscard]] static auto references_to(const ml::array& array) noexcept -> std::size_t;
        [[nodiscard]] static auto results_of(const ml::array& array) -> std::vector<ml::array>;

        [[nodiscard]] auto node() const noexcept -> const detail::node& { return m_node; }
        [[nodiscard]] auto inputs() const noexcept -> std::span<const ml::array> { return m_inputs; }
        [[nodiscard]] auto error() const noexcept -> const std::optional<rei::error>&;
        [[nodiscard]] auto location() const noexcept -> std::source_location;
        [[nodiscard]] auto let_go() const noexcept -> bool;

        [[nodiscard]] static auto hold_host_values() -> std::unique_lock<std::mutex>;
        auto settle(std::vector<std::any> values) -> void;
        [[nodiscard]] auto users() noexcept -> std::atomic<std::uint64_t>& { return m_users; }
    };

    class claims {
      private:
        std::uint64_t m_owner;
        bool m_shares_leaves;
        std::vector<std::reference_wrapper<std::atomic<std::uint64_t>>> m_claimed{};

      public:
        claims(std::uint64_t engine, bool shares_leaves) noexcept;
        claims(claims&&) noexcept = default;
        auto operator=(claims&&) -> claims& = delete;
        ~claims();

        [[nodiscard]] auto take(detail::operation& source) -> bool;
    };

    struct walk {
        std::vector<ml::array> order{};
        detail::places places{};
        std::optional<detail::claims> claims{};
        std::optional<ml::array> refused{};

        auto add(const ml::array& array) -> void;
        auto sort() -> void;
    };

    [[nodiscard]] auto name_of(const detail::node& node) noexcept -> std::string_view;
    [[nodiscard]] auto error_of(const ml::array& array, std::error_code code, std::string_view reason)
        -> rei::error;
    [[nodiscard]] auto error_of(const ml::array& array, const rei::error& error) -> rei::error;
    [[nodiscard]] auto first_failed(std::span<const ml::array> arrays) -> std::optional<ml::array>;
    [[nodiscard]] auto walk_from(std::span<const ml::array> arrays, std::optional<detail::claims> claims = {})
        -> detail::walk;
    [[nodiscard]] auto reachable(std::span<const ml::array> from) -> std::vector<ml::array>;
} // namespace rei::ml::detail
