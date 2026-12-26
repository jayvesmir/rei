#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
    class recorder;

    struct candidate {
        backend::choice choice;
        bool is_exact{true};
    };

    enum class rectifier : std::uint32_t { none, relu, leaky_relu };

    struct tail_operands {
        backend::tensor factor;
        backend::tensor addend;
        backend::rectifier function;
        double leak;
    };

    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::random& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::unary& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::binary& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::comparison& node,
                              const ml::array& array) -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::select& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::convert& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::reduce& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::matmul& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::convolve& node,
                              const ml::array& array) -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::max_pool& node,
                              const ml::array& array) -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::resize& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::sample& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::take& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::argsort& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::arrange& node, const ml::array& array)
        -> backend::chosen;
    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::concatenate& node,
                              const ml::array& array) -> backend::chosen;

    [[nodiscard]] auto choose(const backend::facts& facts, const nodes::kernel& node, const ml::array& array)
        -> backend::chosen;

    [[nodiscard]] auto candidates(const backend::facts& facts, const nodes::matmul& node,
                                  const ml::array& array) -> std::vector<backend::candidate>;
    [[nodiscard]] auto candidates(const backend::facts& facts, const nodes::convolve& node,
                                  const ml::array& array) -> std::vector<backend::candidate>;
    [[nodiscard]] auto describe(const backend::facts& facts, const nodes::matmul& node,
                                const backend::choice& choice) -> std::string;
    [[nodiscard]] auto describe(const backend::facts& facts, const nodes::convolve& node,
                                const backend::choice& choice) -> std::string;
    [[nodiscard]] auto takes_a_tail(const nodes::convolve& node, const backend::choice& choice,
                                    const ml::array& array) -> bool;
    [[nodiscard]] auto operands_of(const backend::tail& tail, const backend::tensor& stand_in,
                                   ml::dtype dtype) -> std::expected<backend::tail_operands, rei::error>;

    auto record(backend::recorder& recorder, const nodes::random& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::unary& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::binary& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::comparison& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::select& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::convert& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::reduce& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::matmul& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::convolve& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::convolve& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tail& tail,
                const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::max_pool& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::resize& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::sample& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::take& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::argsort& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::arrange& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
    auto record(backend::recorder& recorder, const nodes::concatenate& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded;
} // namespace rei::ml::backend
