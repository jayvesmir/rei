#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/small_vector.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    namespace nodes = ml::detail::nodes;

    class recorder;

    using extents = detail::small_vector<std::uint64_t, ml::detail::max_rank>;

    struct choice {
        std::optional<std::string_view> kernel{};
        std::optional<ml::path> path{};
        std::uint32_t variant{};
        std::optional<std::uint32_t> lanes{};
        bool adds_in_parts{false};
    };

    struct candidate {
        detail::choice choice;
        bool is_exact{true};
    };

    struct facts {
        std::vector<gpu::vk::feature> features{};
        std::vector<gpu::vk::cooperative_matrix_properties> matrices{};
        gpu::vk::subgroup_sizes subgroups{};
        std::uint64_t largest_buffer{};
        std::uint64_t shared_memory{};
        std::uint32_t threads_of_a_group{};
        std::uint32_t subgroups_of_a_group{};
        std::array<std::uint32_t, 3> most_groups{};
        bool joins_steps{false};
        bool narrow_float64{false};
        vk::preference prefer{vk::preference::speed};
        std::unordered_map<std::string, vk::tuned_operation> tuned{};
    };

    struct storage {
        std::uint64_t engine{};
        std::shared_ptr<const gpu::vk::buffer> buffer{};
        bool wrapped{false};
        std::uint64_t offset{};
        detail::extents strides{};
        std::optional<ml::path> path{};
        std::optional<gpu::vk::ticket> filled_by{};
    };

    struct tensor {
        ml::dtype dtype;
        detail::extents extents;
        detail::storage storage;
    };

    enum class rectifier : std::uint32_t { none, relu, leaky_relu };

    struct tail {
        std::optional<detail::tensor> factor{};
        std::optional<detail::tensor> addend{};
        std::optional<nodes::unary> function{};
    };

    using chosen = std::expected<detail::choice, rei::error>;
    using recorded = std::expected<void, rei::error>;

    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::random& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::unary& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::binary& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::comparison& node,
                              const ml::array& array) -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::select& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::convert& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::reduce& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::matmul& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::max_pool& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::resize& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::sample& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::take& node, const ml::array& array)
        -> detail::chosen;
    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::concatenate& node,
                              const ml::array& array) -> detail::chosen;

    [[nodiscard]] auto choose(const detail::facts& facts, const nodes::kernel& node, const ml::array& array)
        -> detail::chosen;

    [[nodiscard]] auto candidates(const detail::facts& facts, const nodes::matmul& node,
                                  const ml::array& array) -> std::vector<detail::candidate>;
    [[nodiscard]] auto candidates(const detail::facts& facts, const nodes::convolve& node,
                                  const ml::array& array) -> std::vector<detail::candidate>;
    [[nodiscard]] auto describe(const nodes::matmul& node, const detail::choice& choice) -> std::string;
    [[nodiscard]] auto describe(const nodes::convolve& node, const detail::choice& choice) -> std::string;
    [[nodiscard]] auto takes_a_tail(const nodes::convolve& node, const detail::choice& choice,
                                    const ml::array& array) -> bool;
    [[nodiscard]] auto function_of(const detail::tail& tail) noexcept -> detail::rectifier;
    [[nodiscard]] auto leak_of(const detail::tail& tail, ml::dtype dtype)
        -> std::expected<double, rei::error>;

    auto record(detail::recorder& recorder, const nodes::random& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::unary& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::binary& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::comparison& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::select& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::convert& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::reduce& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::matmul& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tail& tail,
                const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::max_pool& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::resize& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::sample& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::take& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::concatenate& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
    auto record(detail::recorder& recorder, const nodes::kernel& node, std::span<const detail::tensor> inputs,
                std::span<const detail::tensor> results) -> detail::recorded;
} // namespace rei::ml::vk::detail
