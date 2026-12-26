#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/metal/engine.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"

namespace rei::ml::tests {
    class bench : public tests::checks {
      private:
        std::optional<gpu::metal::device> m_device;
        std::optional<ml::metal::engine> m_engine;
        bool m_has_matrices{true};

        [[nodiscard]] auto _options_of(const tests::engine_options& options) const
            -> ml::metal::engine_options {
            return {
                .narrow_float64 = options.narrow_float64,
                .fuse = options.fuse,
                .prefer = options.prefer,
                .matrices = m_has_matrices ? options.matrices : ml::matrix_units::never,
                .memory_limit = options.memory_limit,
                .overwrite_freed = options.overwrite_freed,
                .neural_engine = std::getenv("REI_ML_TESTS_NEURAL_ENGINE") != nullptr,
            };
        }

        [[nodiscard]] auto _runs(std::string_view kernel) const -> bool {
            constexpr auto lanes_of_a_matrix = 32U;
            const auto made = gpu::metal::compute_pipeline::make(
                *m_device,
                {.text = std::format("#include <metal_stdlib>\nusing namespace metal;\n{}", kernel)});

            return made && made->lanes() == lanes_of_a_matrix;
        }

        [[nodiscard]] auto _does_without(tests::without part) const -> bool {
            switch (part) {
            case tests::without::float64:
            case tests::without::int64_sums:
            case tests::without::matrices:
                return true;
            case tests::without::float32_sums:
                return !path_of_sums();
            case tests::without::float16:
            case tests::without::int8:
            case tests::without::int16:
                return false;
            }

            std::unreachable();
        }

      protected:
        using engine_type = ml::metal::engine;

        static constexpr auto out_of_memory = gpu::metal::error_code::out_of_memory;
        static constexpr auto tiles_slopes_of_weights = false;
        static constexpr auto winograd_stands_before_tiles = true;

        auto TearDown() -> void override {
            m_engine.reset();
            m_device.reset();
        }

        auto open_metal(const ml::metal::engine_options& options) -> void {
            m_engine.reset();
            if (!m_device) {
                auto device = gpu::metal::device::make();
                if (!device && device.error().code() == gpu::metal::error_code::no_suitable_device) {
                    GTEST_SKIP() << device.error();
                }
                ASSERT_TRUE(device) << device.error();
                m_device = std::move(*device);
            }

            auto engine = ml::metal::engine::make(*m_device, options);
            ASSERT_TRUE(engine) << engine.error();
            m_engine = std::move(*engine);
        }

        auto open(std::initializer_list<tests::without> withheld, const tests::engine_options& options)
            -> void {
            m_has_matrices = !std::ranges::contains(withheld, tests::without::matrices);
            open_metal(_options_of(options));
            if (ready() && !std::ranges::all_of(
                               withheld, [&](tests::without part) -> bool { return _does_without(part); })) {
                m_engine.reset();
            }
        }

        static auto open_with_other_tilings([[maybe_unused]] std::span<const ml::array> products) -> bool {
            return false;
        }

        [[nodiscard]] auto ready() const -> bool { return m_engine.has_value(); }
        [[nodiscard]] auto device() const -> const gpu::metal::device& { return *m_device; }
        [[nodiscard]] auto engine() const -> const ml::metal::engine& { return *m_engine; }

        [[nodiscard]] auto another_engine(const tests::engine_options& options = {}) const
            -> ml::metal::engine {
            return *ml::metal::engine::make(*m_device, _options_of(options));
        }

        auto take_long(gpu::metal::commands& commands, std::uint32_t length) const -> void {
            constexpr auto short_dispatches = 100U;
            constexpr auto text = R"(
                kernel void count(device uint* number [[buffer(0)]]) {
                    uint value = *number;
                    for (uint i = 0; i < 100000; i++) {
                        value = (value * 1664525u) + 1013904223u;
                    }
                    *number = value;
                }
            )";
            const auto number = gpu::metal::buffer::make(*m_device, {.size = sizeof(std::uint32_t)});
            EXPECT_TRUE(number) << number.error();
            const auto count = gpu::metal::compute_pipeline::make(*m_device, {.text = text});
            EXPECT_TRUE(count) << count.error();

            commands.bind(*count);
            commands.bind(0, *number);
            for (auto i = 0U; i < length * short_dispatches; i++) {
                commands.dispatch(1);
                commands.barrier();
            }
        }

        [[nodiscard]] auto keep_busy(std::uint32_t length) const -> gpu::metal::ticket {
            constexpr auto submissions = 4U;
            auto last = gpu::metal::ticket{};
            for (auto i = 0U; i < length * submissions; i++) {
                auto commands = m_device->record("busy");
                take_long(commands, 1);
                const auto submitted = m_device->submit(std::move(commands));
                EXPECT_TRUE(submitted) << submitted.error();
                last = submitted.value_or(last);
            }

            return last;
        }

        template <typename AttemptType> static auto overtakes_long_work(const AttemptType& attempt) -> bool {
            constexpr auto longest = 8U;
            for (auto length = 1U; length <= longest; length *= 2) {
                if (attempt(length)) {
                    return true;
                }
            }

            return false;
        }

        [[nodiscard]] static auto computes(ml::dtype dtype) -> bool {
            return dtype != ml::dtype::bfloat16 && dtype != ml::dtype::float64;
        }

        [[nodiscard]] auto path_of_sums() const -> std::optional<ml::path> {
            return _runs(R"(
                kernel void add(device atomic_float* sum [[buffer(0)]]) {
                    atomic_fetch_add_explicit(sum, 1.0f, memory_order_relaxed);
                }
            )")
                       ? std::optional{ml::path::generic}
                       : std::nullopt;
        }

        [[nodiscard]] auto built_matrices() const -> std::vector<ml::dtype> {
            auto listed = std::vector<ml::dtype>{};
            if (!m_has_matrices) {
                return listed;
            }

            for (const auto& [dtype, element] : {
                     std::pair{ml::dtype::float32, "float"},
                     std::pair{ml::dtype::float16, "half"},
                     std::pair{ml::dtype::bfloat16, "bfloat"},
                 }) {
                if (_runs(std::format(R"(
                        kernel void multiply(device const {0}* given [[buffer(0)]],
                                             device float* product [[buffer(1)]]) {{
                            simdgroup_matrix<{0}, 8, 8> factor;
                            simdgroup_load(factor, given, 8);
                            simdgroup_float8x8 sum(0.0f);
                            simdgroup_multiply_accumulate(sum, factor, factor, sum);
                            simdgroup_store(sum, product, 8);
                        }}
                    )",
                                      element))) {
                    listed.push_back(dtype);
                }
            }

            return listed;
        }

        [[nodiscard]] auto side_of_matrices() const -> std::uint32_t {
            return built_matrices().empty() ? 0 : 8;
        }

        [[nodiscard]] auto wrapped(const ml::tensor& tensor, std::uint64_t offset = 0,
                                   std::uint64_t behind = 0) const -> ml::array {
            auto buffer =
                gpu::metal::buffer::make(*m_device, {.size = offset + tensor.bytes().size() + behind});
            EXPECT_TRUE(buffer) << buffer.error();
            std::ranges::fill(buffer->bytes(), std::byte{0xA5});
            std::ranges::copy(tensor.bytes(), buffer->bytes().subspan(offset).begin());

            return engine().wrap(std::make_shared<const gpu::metal::buffer>(std::move(*buffer)),
                                 tensor.dtype(), tensor.shape(), offset);
        }
    };
} // namespace rei::ml::tests
