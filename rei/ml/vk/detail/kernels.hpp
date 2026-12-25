#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/recording.hpp"

namespace rei::ml::vk::detail {
    class recorder;
    class recording;

    struct candidate {
        detail::choice choice;
        bool is_exact{true};
    };

    enum class rectifier : std::uint32_t { none, relu, leaky_relu };

    struct tail {
        std::optional<detail::tensor> factor{};
        std::optional<detail::tensor> addend{};
        std::optional<nodes::unary> function{};
    };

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
    [[nodiscard]] auto describe(const detail::facts& facts, const nodes::matmul& node,
                                const detail::choice& choice) -> std::string;
    [[nodiscard]] auto describe(const detail::facts& facts, const nodes::convolve& node,
                                const detail::choice& choice) -> std::string;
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
    auto record(detail::recording& recording, const nodes::kernel& node,
                std::span<const detail::tensor> inputs, std::span<const detail::tensor> results)
        -> detail::recorded;
} // namespace rei::ml::vk::detail
