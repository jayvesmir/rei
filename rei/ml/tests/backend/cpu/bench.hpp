#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/cpu/engine.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"

namespace rei::ml::tests {
    class bench : public tests::checks {
      private:
        std::optional<ml::cpu::engine> m_engine;

        static auto _options_of(const tests::engine_options& options) -> ml::cpu::engine_options {
            return {
                .fuse = options.fuse,
                .prefer = options.prefer,
                .memory_limit = options.memory_limit,
                .overwrite_freed = options.overwrite_freed,
            };
        }

        static auto _does_without(std::initializer_list<tests::without> withheld) -> bool {
            const auto misses = [&](tests::without part) -> bool {
                return std::ranges::contains(withheld, part);
            };
            return !misses(tests::without::float64) && !misses(tests::without::int8) &&
                   !misses(tests::without::int16) &&
                   !(misses(tests::without::float32_sums) && misses(tests::without::int64_sums));
        }

      protected:
        using engine_type = ml::cpu::engine;

        static inline const auto out_of_memory = std::make_error_code(std::errc::not_enough_memory);
        static constexpr auto joins_tails = false;
        static constexpr auto counts_in_32_bits = false;
        static constexpr auto computes_at_once = true;
        static constexpr auto has_every_kernel_in_float64 = true;

        static auto kernel_of_small_products() -> std::string_view { return backend::cpu::vector_unit(); }

        auto TearDown() -> void override { m_engine.reset(); }

        auto open(std::initializer_list<tests::without> withheld, const tests::engine_options& options)
            -> void {
            m_engine.reset();
            if (!_does_without(withheld)) {
                return;
            }

            auto chosen = _options_of(options);
            if (std::ranges::contains(withheld, tests::without::matrices)) {
                chosen.prefer = ml::preference::plain;
            }
            auto engine = ml::cpu::engine::make(chosen);
            ASSERT_TRUE(engine) << engine.error();
            m_engine = std::move(*engine);
        }

        static auto open_with_other_tilings([[maybe_unused]] std::span<const ml::array> products) -> bool {
            return false;
        }

        [[nodiscard]] auto ready() const -> bool { return m_engine.has_value(); }
        [[nodiscard]] auto engine() const -> const ml::cpu::engine& { return *m_engine; }

        [[nodiscard]] static auto another_engine(const tests::engine_options& options = {})
            -> ml::cpu::engine {
            return *ml::cpu::engine::make(_options_of(options));
        }

        [[nodiscard]] static auto computes(ml::dtype dtype) -> bool {
            return dtype != ml::dtype::float16 && dtype != ml::dtype::bfloat16;
        }

        [[nodiscard]] static auto path_of_sums() -> std::optional<ml::path> { return ml::path::generic; }

        [[nodiscard]] static auto built_matrices() -> std::vector<ml::dtype> { return {}; }
        [[nodiscard]] static auto side_of_matrices() -> std::uint32_t { return 0; }

        [[nodiscard]] static auto wrapped(const ml::tensor& tensor, [[maybe_unused]] std::uint64_t offset = 0,
                                          [[maybe_unused]] std::uint64_t behind = 0) -> ml::array {
            return ml::array{tensor};
        }
    };
} // namespace rei::ml::tests
