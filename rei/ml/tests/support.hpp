#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/engine.hpp"

namespace rei::ml::tests {
    class vulkan : public testing::Test {
      private:
        struct log {
            std::mutex mutex;
            std::vector<std::string> messages;
        };

        std::shared_ptr<vulkan::log> m_log{std::make_shared<vulkan::log>()};
        std::optional<gpu::vk::instance> m_instance;
        std::optional<gpu::vk::device> m_device;

        static auto _unavailable(const rei::error& error) -> bool {
            const auto* const required = std::getenv("REI_GPU_VK_REQUIRE_DRIVER");
            const auto code = error.code();

            return (required == nullptr || std::string_view{required} != "1") &&
                   (code == gpu::vk::error_code::loader_not_found ||
                    code == gpu::vk::error_code::missing_layer ||
                    code == gpu::vk::error_code::missing_extension ||
                    code == gpu::vk::error_code::no_suitable_device);
        }

      protected:
        auto TearDown() -> void override {
            m_device.reset();
            m_instance.reset();

            if (!IsSkipped()) {
                EXPECT_TRUE(m_log->messages.empty()) << testing::PrintToString(m_log->messages);
            }
        }

        auto make_device(const gpu::vk::device_options& options = {}) -> void {
            m_device.reset();

            if (!m_instance) {
                auto instance = gpu::vk::instance::make({
                    .validation = gpu::vk::validation::full,
                    .on_message = [log = m_log](const gpu::vk::message& message) -> void {
                        const auto lock = std::scoped_lock{log->mutex};

                        if (message.severity >= gpu::vk::severity::warning) {
                            log->messages.push_back(std::format("{}: {}", message.id, message.text));
                        }
                    },
                });
                if (!instance && _unavailable(instance.error())) {
                    GTEST_SKIP() << instance.error();
                }
                ASSERT_TRUE(instance) << instance.error();

                m_instance = std::move(*instance);
            }

            auto device = gpu::vk::device::make(*m_instance, options);
            if (!device && _unavailable(device.error())) {
                GTEST_SKIP() << device.error();
            }
            ASSERT_TRUE(device) << device.error();

            m_device = std::move(*device);
        }

        [[nodiscard]] auto ready() const -> bool { return m_device.has_value(); }
        [[nodiscard]] auto device() const -> const gpu::vk::device& { return *m_device; }
    };

    class engines : public tests::vulkan {
      private:
        std::optional<ml::vk::engine> m_engine;

      protected:
        auto TearDown() -> void override {
            m_engine.reset();
            vulkan::TearDown();
        }

        auto make_engine(std::initializer_list<gpu::vk::feature> withheld = {},
                         const ml::vk::engine_options& options = {}) -> void {
            m_engine.reset();

            auto wanted = ml::vk::engine::features();
            std::erase_if(wanted, [&](gpu::vk::feature feature) -> bool {
                return std::ranges::contains(withheld, feature);
            });

            make_device({.prefer = std::move(wanted), .compute = true});
            if (!ready()) {
                return;
            }

            auto chosen = options;
            chosen.overwrite_freed = options.overwrite_freed || std::getenv("ML_OVERWRITE_FREED") != nullptr;
            auto engine = ml::vk::engine::make(device(), chosen);
            ASSERT_TRUE(engine) << engine.error();

            m_engine = std::move(*engine);
        }

        [[nodiscard]] auto engine() const -> const ml::vk::engine& { return *m_engine; }

        template <ml::element ValueType>
        static auto array_of(ml::dtype dtype, ml::shape shape, std::span<const ValueType> values)
            -> ml::array {
            auto tensor = ml::tensor::make(dtype, std::move(shape));
            EXPECT_TRUE(tensor) << tensor.error();
            EXPECT_EQ(tensor->template values<ValueType>()->size(), values.size());
            std::ranges::copy(values, tensor->template values<ValueType>()->begin());

            return ml::array{std::move(*tensor)};
        }

        template <ml::element ValueType>
        [[nodiscard]] auto values_of(const ml::array& array) const -> std::vector<ValueType> {
            const auto tensor = m_engine->read(array);
            EXPECT_TRUE(tensor) << tensor.error();

            return tensor ? std::ranges::to<std::vector>(*tensor->template values<ValueType>())
                          : std::vector<ValueType>{};
        }

        static auto reference() -> const ml::model& {
            static const auto model = [] -> ml::model {
                const auto* const file = std::getenv("ML_REFERENCE");
                if (file == nullptr) {
                    ADD_FAILURE() << "ML_REFERENCE should name reference.safetensors";
                    return {};
                }

                auto opened = rei::formats::safetensors::open(file);
                EXPECT_TRUE(opened) << opened.error();
                return opened ? std::move(*opened) : ml::model{};
            }();

            return model;
        }

        template <typename HostType>
        static auto numbers(ml::dtype dtype, ml::shape shape, const std::vector<HostType>& values)
            -> ml::array {
            if constexpr (std::same_as<HostType, double>) {
                const auto view = ml::tensor_view::make(ml::dtype::float64, std::move(shape),
                                                        std::as_bytes(std::span{values}));
                return ml::array{*ml::convert(*view, dtype)};
            } else {
                return array_of<HostType>(dtype, std::move(shape), values);
            }
        }

        template <typename HostType>
        [[nodiscard]] auto read(const ml::array& array) const -> std::vector<HostType> {
            const auto tensor = engine().read(array);
            EXPECT_TRUE(tensor) << tensor.error();
            if (!tensor) {
                return {};
            }

            if constexpr (std::same_as<HostType, double>) {
                const auto wide = ml::convert(tensor->view(), ml::dtype::float64);
                return std::ranges::to<std::vector>(*wide->template values<double>());
            } else {
                return std::ranges::to<std::vector>(*tensor->template values<HostType>());
            }
        }

        template <typename HostType>
        [[nodiscard]] auto rounded(ml::dtype dtype, const std::vector<HostType>& values) const
            -> std::vector<HostType> {
            return read<HostType>(numbers<HostType>(dtype, {values.size()}, values));
        }

        static auto part_of_a_larger_one(const ml::array& value, const ml::axes& order) -> ml::array {
            const auto rank = static_cast<std::int32_t>(order.size());
            auto larger = ml::transpose(value, order);
            for (auto axis = 0; axis < rank; axis++) {
                auto extents = std::ranges::to<std::vector>(larger.shape().extents());
                extents[axis] = 1;
                auto filled = *ml::tensor::make(value.dtype(), ml::shape{std::move(extents)});
                std::ranges::fill(filled.bytes(), std::byte{0xFF});
                const auto around = ml::array{std::move(filled)};
                larger = ml::concatenate({around, larger, around}, axis);
            }

            auto result = ml::transpose(larger, order);
            for (auto axis = 0; axis < rank; axis++) {
                result = ml::slice(result, axis, {.begin = 1, .end = 1 + value.shape().extents()[axis]});
            }

            return result;
        }

        [[nodiscard]] auto built_matrices() const -> std::vector<ml::dtype> {
            using gpu::vk::component_type;

            const auto entries = device().cooperative_matrices();
            EXPECT_TRUE(entries) << entries.error();

            auto listed = std::vector<ml::dtype>{};
            for (const auto& [dtype, element, total, smallest] : {
                     std::tuple{ml::dtype::float16, component_type::float16, component_type::float32, 8U},
                     std::tuple{ml::dtype::bfloat16, component_type::bfloat16, component_type::float32, 16U},
                     std::tuple{ml::dtype::float8_e4m3, component_type::float8_e4m3, component_type::float32,
                                16U},
                     std::tuple{ml::dtype::float8_e5m2, component_type::float8_e5m2, component_type::float32,
                                16U},
                     std::tuple{ml::dtype::int8, component_type::sint8, component_type::sint32, 8U},
                     std::tuple{ml::dtype::uint8, component_type::uint8, component_type::uint32, 8U},
                 }) {
                if (std::ranges::any_of(
                        *entries, [&](const gpu::vk::cooperative_matrix_properties& entry) -> bool {
                            return entry.left == element && entry.right == element && entry.addend == total &&
                                   entry.result == total && !entry.saturating &&
                                   entry.scope == gpu::vk::scope::subgroup && entry.rows == entry.columns &&
                                   entry.rows == entry.inner && (entry.rows == smallest || entry.rows == 16);
                        })) {
                    listed.push_back(dtype);
                }
            }

            return listed;
        }
    };

    class engines_apart : public tests::engines {
      private:
        std::optional<ml::vk::engine> m_apart;

        static auto _numbers_in(const ml::vk::engine& engine, const ml::array& array) -> std::vector<double> {
            const auto tensor = engine.read(array);
            EXPECT_TRUE(tensor) << tensor.error();
            if (!tensor) {
                return {};
            }

            const auto wide = ml::convert(tensor->view(), ml::dtype::float64);
            return std::ranges::to<std::vector>(*wide->values<double>());
        }

      protected:
        auto TearDown() -> void override {
            m_apart.reset();
            engines::TearDown();
        }

        auto make_engines(std::initializer_list<gpu::vk::feature> withheld = {},
                          const ml::vk::engine_options& options = {}) -> void {
            m_apart.reset();
            make_engine(withheld, options);
            if (!ready()) {
                return;
            }

            auto unfused = options;
            unfused.fuse = false;
            auto apart = ml::vk::engine::make(device(), unfused);
            ASSERT_TRUE(apart) << apart.error();
            m_apart = std::move(*apart);
        }

        [[nodiscard]] auto apart() const -> const ml::vk::engine& { return *m_apart; }

        static auto steps_of(const ml::vk::engine& engine, const ml::array& array)
            -> std::vector<std::string> {
            const auto steps = engine.explain({array});
            EXPECT_TRUE(steps) << steps.error();

            auto found = std::vector<std::string>{};
            for (const auto& step : steps.value_or(std::vector<ml::engine_step>{})) {
                auto& name = found.emplace_back(step.operation);
                for (const auto fused : step.fused) {
                    name += std::format(" {}", fused);
                }
            }

            return found;
        }

        auto expect_as_apart(const ml::array& array, const ml::array& computed_apart) const -> void {
            const auto found = _numbers_in(engine(), array);
            const auto expected = _numbers_in(*m_apart, computed_apart);
            ASSERT_EQ(found.size(), expected.size());

            const auto wrong = std::ranges::mismatch(found, expected, [](double left, double right) -> bool {
                return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right) ||
                       (std::isnan(left) && std::isnan(right));
            });
            EXPECT_TRUE(wrong.in1 == found.end()) << std::format(
                "element {} is {:a} and not {:a}", wrong.in1 - found.begin(), *wrong.in1, *wrong.in2);
        }
    };
} // namespace rei::ml::tests
