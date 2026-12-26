#pragma once

#include <algorithm>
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
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/pool.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/backend/vk/tuned.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/support.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::tests {
    class vulkan : public tests::checks {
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

        template <typename RecordType>
        [[nodiscard]] auto bytes_recorded(const backend::facts& facts, std::span<const ml::tensor> given,
                                          const ml::array& made, const RecordType& record) const
            -> std::vector<std::byte> {
            auto another = *backend::vk::device::make(device(), {});
            const auto pool =
                std::make_shared<backend::memory_pool<backend::vk::device>>(another, std::nullopt);
            auto recording = another.record("another device", pool->lender());
            auto recorder = backend::recorder{facts, recording.target()};

            auto operands = std::vector<backend::tensor>{};
            for (const auto& tensor : given) {
                operands.push_back(*recorder.scratch(
                    tensor.dtype(), std::ranges::to<backend::extents>(tensor.shape().extents())));
                recording.commands().upload(backend::vk::buffer_of(operands.back().storage.memory),
                                            tensor.bytes());
            }
            const auto result =
                *recorder.scratch(made.dtype(), std::ranges::to<backend::extents>(made.shape().extents()));
            const auto recorded = record(recorder, operands, result);
            EXPECT_TRUE(recorded) << recorded.error();
            recorder.wait_for_writes();

            auto bytes = std::vector<std::byte>(*made.shape().elements() * ml::bits(made.dtype()) / 8);
            const auto target =
                *gpu::vk::buffer::make(device(), {
                                                     .size = bytes.size(),
                                                     .usage = gpu::vk::buffer_usage::transfer_dst,
                                                     .host = gpu::vk::host_access::read_write,
                                                 });
            recording.commands().copy(backend::vk::buffer_of(result.storage.memory), target,
                                      {.size = bytes.size()});
            const auto ticket = another.submit(std::move(recording), {});
            EXPECT_TRUE(ticket) << ticket.error();
            EXPECT_TRUE(device().wait(*ticket));
            EXPECT_TRUE(target.read(bytes));

            return bytes;
        }

        [[nodiscard]] auto ready() const -> bool { return m_device.has_value(); }
        [[nodiscard]] auto device() const -> const gpu::vk::device& { return *m_device; }
    };

    class bench : public tests::vulkan {
      private:
        std::optional<ml::vk::engine> m_engine;

        static auto _feature_of(tests::without part) -> gpu::vk::feature {
            switch (part) {
            case tests::without::float16:
                return gpu::vk::feature::shader_float16;
            case tests::without::float64:
                return gpu::vk::feature::shader_float64;
            case tests::without::int8:
                return gpu::vk::feature::shader_int8;
            case tests::without::int16:
                return gpu::vk::feature::shader_int16;
            case tests::without::matrices:
                return gpu::vk::feature::cooperative_matrix_khr;
            case tests::without::float32_sums:
                return gpu::vk::feature::shader_buffer_float32_atomic_add_ext;
            case tests::without::int64_sums:
                return gpu::vk::feature::shader_buffer_int64_atomics;
            }

            std::unreachable();
        }

        static auto _options_of(const tests::engine_options& options) -> ml::vk::engine_options {
            return {
                .narrow_float64 = options.narrow_float64,
                .fuse = options.fuse,
                .prefer = options.prefer,
                .matrices = options.matrices,
                .memory_limit = options.memory_limit,
                .overwrite_freed = options.overwrite_freed,
            };
        }

      protected:
        using engine_type = ml::vk::engine;

        static constexpr auto out_of_memory = gpu::vk::error_code::out_of_memory;

        auto TearDown() -> void override {
            m_engine.reset();
            vulkan::TearDown();
        }

        auto open(std::initializer_list<tests::without> withheld, const tests::engine_options& options)
            -> void {
            open_vulkan(withheld | std::views::transform(&bench::_feature_of) |
                            std::ranges::to<std::vector>(),
                        _options_of(options));
        }

        auto open_vulkan(const std::vector<gpu::vk::feature>& withheld, const ml::vk::engine_options& options)
            -> void {
            m_engine.reset();

            auto wanted = ml::vk::engine::features();
            std::erase_if(wanted, [&](gpu::vk::feature feature) -> bool {
                return std::ranges::contains(withheld, feature);
            });

            make_device({.prefer = std::move(wanted), .compute = true});
            if (!vulkan::ready()) {
                return;
            }

            auto engine = ml::vk::engine::make(device(), options);
            ASSERT_TRUE(engine) << engine.error();

            m_engine = std::move(*engine);
        }

        auto open_with_other_tilings(std::span<const ml::array> products) -> bool {
            const auto facts = backend::vk::device::make(device(), {})->facts();
            auto table = ml::vk::tuning{.device = device().physical().name};
            for (const auto& product : products) {
                const auto given = backend::candidates(facts, product);
                const auto other = std::ranges::find_if(given, [&](const backend::candidate& each) -> bool {
                    return each.choice.path == ml::path::hardware &&
                           each.choice.variant != given.front().choice.variant;
                });
                if (other != given.end()) {
                    table.operations.push_back(*backend::vk::entry_of(product, *other));
                }
            }
            if (table.operations.empty()) {
                return false;
            }

            open_vulkan({}, {.tuning = std::move(table)});
            EXPECT_TRUE(ready() && engine().unused_tuning().empty());
            return ready();
        }

        [[nodiscard]] auto ready() const -> bool { return m_engine.has_value(); }
        [[nodiscard]] auto engine() const -> const ml::vk::engine& { return *m_engine; }

        [[nodiscard]] auto another_engine(const tests::engine_options& options = {}) const -> ml::vk::engine {
            return *ml::vk::engine::make(device(), _options_of(options));
        }

        [[nodiscard]] auto computes(ml::dtype dtype) const -> bool {
            const auto levels = ml::vk::support(device(), dtype);
            return levels.storage && levels.arithmetic;
        }

        [[nodiscard]] auto path_of_sums() const -> std::optional<ml::path> {
            if (device().has(gpu::vk::feature::shader_buffer_int64_atomics)) {
                return ml::path::hardware;
            }
            if (device().has(gpu::vk::feature::shader_buffer_float32_atomic_add_ext)) {
                return ml::path::generic;
            }

            return std::nullopt;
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

        [[nodiscard]] auto side_of_matrices() const -> std::uint32_t {
            const auto listed = device().cooperative_matrices().value_or(
                std::vector<gpu::vk::cooperative_matrix_properties>{});
            return std::ranges::fold_left(
                listed | std::views::transform(&gpu::vk::cooperative_matrix_properties::rows), 0U,
                std::ranges::max);
        }

        [[nodiscard]] auto wrapped(const ml::tensor& tensor, std::uint64_t offset = 0,
                                   std::uint64_t behind = 0) const -> ml::array {
            auto bytes = std::vector(offset, std::byte{0xA5});
            bytes.append_range(tensor.bytes());
            bytes.resize(bytes.size() + behind, std::byte{0xA5});

            auto buffer = gpu::vk::buffer::make(device(), {
                                                              .size = bytes.size(),
                                                              .usage = gpu::vk::buffer_usage::storage_buffer,
                                                              .host = gpu::vk::host_access::write,
                                                          });
            EXPECT_TRUE(buffer) << buffer.error();
            const auto written = buffer->write(bytes);
            EXPECT_TRUE(written) << written.error();

            return engine().wrap(std::make_shared<const gpu::vk::buffer>(std::move(*buffer)), tensor.dtype(),
                                 tensor.shape(), offset);
        }
    };
} // namespace rei::ml::tests
