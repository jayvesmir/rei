#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tests/bench.hpp"
#include "rei/ml/tests/loaders/bits.hpp"
#include "rei/ml/tests/loaders/index.hpp"
#include "rei/ml/tests/loaders/typed_float16.hpp"
#include "rei/ml/tests/loaders/typed_float64.hpp"
#include "rei/ml/tests/loaders/typed_int64.hpp"
#include "rei/ml/tests/loaders/typed_int8.hpp"
#include "rei/ml/tests/loaders/typed_uint16.hpp"
#include "rei/ml/tests/loaders/wide_bfloat16.hpp"
#include "rei/ml/tests/loaders/wide_float8_e4m3.hpp"
#include "rei/ml/tests/loaders/wide_float8_e5m2.hpp"
#include "rei/ml/vk/support.hpp"
#include "rei/ml/vk/tensor.hpp"

namespace rei::ml::tests {
    namespace {
        namespace experimental = vk::experimental;

#if defined(_WIN32)
        constexpr auto sdk_libraries = std::string_view{"Bin"};
#else
        constexpr auto sdk_libraries = std::string_view{"lib"};
#endif

        using loaded = std::array<std::uint32_t, 2>;

        struct packed {
            std::vector<std::byte> bytes;
            std::uint32_t count;
        };

        struct bits_case {
            ml::dtype dtype;
            packed elements;
            std::vector<loaded> expected;
        };

        struct typed_reading {
            std::vector<loaded> typed;
            std::vector<loaded> bits;
        };

        struct typed_case {
            std::string_view type;
            std::vector<gpu::vk::feature> features;
            packed elements;
            std::function<
                auto(const gpu::vk::device&, const packed&)->std::expected<typed_reading, rei::error>>
                read;
        };

        template <typename ValueType> auto pack(std::initializer_list<ValueType> values) -> packed {
            return {
                .bytes =
                    std::as_bytes(std::span{values.begin(), values.size()}) | std::ranges::to<std::vector>(),
                .count = static_cast<std::uint32_t>(values.size()),
            };
        }

        template <typename ValueType>
        auto words_of(std::initializer_list<ValueType> values) -> std::vector<loaded> {
            return values | std::views::transform([](const ValueType& value) -> loaded {
                       if constexpr (sizeof(ValueType) == sizeof(loaded)) {
                           return std::bit_cast<loaded>(value);
                       } else {
                           return {std::bit_cast<std::uint32_t>(value), 0};
                       }
                   }) |
                   std::ranges::to<std::vector>();
        }

        auto storage(const gpu::vk::device& device, std::uint64_t size, std::string name)
            -> std::expected<gpu::vk::buffer, rei::error> {
            return gpu::vk::buffer::make(device, {
                                                     .size = size,
                                                     .usage = gpu::vk::buffer_usage::storage_buffer,
                                                     .host = gpu::vk::host_access::read_write,
                                                     .name = std::move(name),
                                                 });
        }

        auto upload(const gpu::vk::device& device, std::span<const std::byte> bytes, std::uint64_t offset = 0)
            -> std::expected<gpu::vk::buffer, rei::error> {
            auto buffer = storage(device, offset + ((bytes.size() + 3) / 4 * 4), "words");
            if (!buffer) {
                return buffer;
            }

            if (const auto written = buffer->write(bytes, offset); !written) {
                return std::unexpected(written.error());
            }

            return buffer;
        }

        template <typename ValueType> auto read(const gpu::vk::buffer& buffer) -> std::vector<ValueType> {
            auto values = std::vector<ValueType>(buffer.size() / sizeof(ValueType));
            EXPECT_TRUE(buffer.read(std::as_writable_bytes(std::span{values})));

            return values;
        }

        template <gpu::vk::descriptor_block SetType, typename ConstantsType>
        auto run(const gpu::vk::device& device, const std::expected<gpu::vk::shader, rei::error>& shader,
                 const SetType& set, const ConstantsType& constants, std::uint32_t threads)
            -> std::expected<void, rei::error> {
            if (!shader) {
                return std::unexpected(shader.error());
            }

            const auto layout =
                gpu::vk::set_layout::make(device, {.bindings = SetType::bindings(), .pushed = true});
            if (!layout) {
                return std::unexpected(layout.error());
            }
            const auto pipeline =
                gpu::vk::compute_pipeline::make(device, {
                                                            .shader = *shader,
                                                            .sets = {*layout},
                                                            .push_constant_size = sizeof(ConstantsType),
                                                        });
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto queue = device.queue();
            auto commands = queue.record("loaders");
            {
                const auto width = shader->local_size().width;
                auto pass = commands.compute();
                pass.bind(*pipeline);
                pass.push_descriptors(set);
                pass.push_constants(constants);
                pass.dispatch((threads + width - 1) / width);
            }

            const auto ticket = queue.submit(std::move(commands));
            if (!ticket) {
                return std::unexpected(ticket.error());
            }

            return device.wait(*ticket);
        }

        auto decode(const gpu::vk::device& device, const gpu::vk::buffer_range& words, std::uint32_t offset,
                    std::uint32_t count, ml::dtype dtype) -> std::expected<std::vector<loaded>, rei::error> {
            const auto results = storage(device, count * sizeof(loaded), "results");
            if (!results) {
                return std::unexpected(results.error());
            }

            const auto block = experimental::tensor_block{.offset = offset, .rank = 1, .extents = {count}};
            const auto ran = run(device, shaders::bits::compute(),
                                 shaders::bits::set_0{.words = words, .results = *results},
                                 shaders::bits::constants{
                                     .source = std::bit_cast<shaders::bits::tensor>(block),
                                     .loader = std::to_underlying(dtype),
                                 },
                                 count);
            if (!ran) {
                return std::unexpected(ran.error());
            }

            return read<loaded>(*results);
        }

        auto decode(const gpu::vk::device& device, const packed& elements, ml::dtype dtype)
            -> std::expected<std::vector<loaded>, rei::error> {
            const auto words = upload(device, elements.bytes);
            if (!words) {
                return std::unexpected(words.error());
            }

            return decode(device, *words, 0, elements.count, dtype);
        }

        template <gpu::vk::descriptor_block SetType, auto make_shader>
        auto read_typed(const gpu::vk::device& device, const packed& elements)
            -> std::expected<typed_reading, rei::error> {
            constexpr auto first_word = std::uint32_t{2};

            const auto words = upload(device, elements.bytes, first_word * 4);
            if (!words) {
                return std::unexpected(words.error());
            }
            const auto typed = storage(device, elements.count * sizeof(loaded), "typed");
            if (!typed) {
                return std::unexpected(typed.error());
            }
            const auto bits = storage(device, elements.count * sizeof(loaded), "bits");
            if (!bits) {
                return std::unexpected(bits.error());
            }

            const auto ran =
                run(device, make_shader(),
                    SetType{.values = *words, .words = *words, .typed = *typed, .bits = *bits},
                    experimental::tensor_block{.offset = first_word, .rank = 1, .extents = {elements.count}},
                    elements.count);
            if (!ran) {
                return std::unexpected(ran.error());
            }

            return typed_reading{.typed = read<loaded>(*typed), .bits = read<loaded>(*bits)};
        }

        class ml_vk_loaders : public vulkan {
          protected:
            auto compare_where_supported(std::span<const typed_case> cases) -> void {
                auto compared = 0uz;
                for (const auto& entry : cases) {
                    make_device({.prefer = entry.features});
                    if (!ready()) {
                        return;
                    }

                    const auto missing =
                        std::ranges::find_if(entry.features, [this](gpu::vk::feature feature) -> bool {
                            return !device().has(feature);
                        });
                    if (missing != entry.features.end()) {
                        std::println("{} skipped: the device lacks {}", entry.type,
                                     gpu::vk::to_string(*missing));
                        continue;
                    }

                    const auto reading = entry.read(device(), entry.elements);
                    ASSERT_TRUE(reading) << entry.type << ": " << reading.error();
                    EXPECT_EQ(reading->typed, reading->bits) << entry.type;
                    compared++;
                }

                if (compared == 0) {
                    GTEST_SKIP() << "the device has none of these types";
                }
            }
        };
    } // namespace

    TEST_F(ml_vk_loaders, bits_loaders_read_every_dtype_with_no_optional_feature) {
        make_device();
        if (!ready()) {
            return;
        }

        const auto cases = std::vector<bits_case>{
            {
                .dtype = ml::dtype::boolean,
                .elements = pack<std::uint8_t>({0, 1, 1, 0, 1}),
                .expected = words_of<std::uint32_t>({0, 1, 1, 0, 1}),
            },
            {
                .dtype = ml::dtype::uint8,
                .elements = pack<std::uint8_t>({0x00, 0x7F, 0x80, 0xFF, 0x12}),
                .expected = words_of<std::uint32_t>({0, 127, 128, 255, 18}),
            },
            {
                .dtype = ml::dtype::int8,
                .elements = pack<std::int8_t>({0, 127, -128, -1, 18}),
                .expected = words_of<std::int32_t>({0, 127, -128, -1, 18}),
            },
            {
                .dtype = ml::dtype::float8_e5m2,
                .elements = pack<std::uint8_t>({0x3C, 0xC0, 0x00, 0x80, 0x3D}),
                .expected = words_of<float>({1.0F, -2.0F, 0.0F, -0.0F, 1.25F}),
            },
            {
                .dtype = ml::dtype::float8_e4m3,
                .elements = pack<std::uint8_t>({0x38, 0xC0, 0x00, 0x80, 0x39}),
                .expected = words_of<float>({1.0F, -2.0F, 0.0F, -0.0F, 1.125F}),
            },
            {
                .dtype = ml::dtype::float8_e4m3fnuz,
                .elements = pack<std::uint8_t>({0x40, 0xC8, 0x00, 0x41, 0x01}),
                .expected = words_of<float>({1.0F, -2.0F, 0.0F, 1.125F, 0x1p-10F}),
            },
            {
                .dtype = ml::dtype::float8_e5m2fnuz,
                .elements = pack<std::uint8_t>({0x40, 0xC4, 0x00, 0x41, 0x01}),
                .expected = words_of<float>({1.0F, -2.0F, 0.0F, 1.25F, 0x1p-17F}),
            },
            {
                .dtype = ml::dtype::int16,
                .elements = pack<std::int16_t>({0, 32767, -32768, -1, 4660}),
                .expected = words_of<std::int32_t>({0, 32767, -32768, -1, 4660}),
            },
            {
                .dtype = ml::dtype::uint16,
                .elements = pack<std::uint16_t>({0x0000, 0x7FFF, 0x8000, 0xFFFF, 0x1234}),
                .expected = words_of<std::uint32_t>({0, 32767, 32768, 65535, 4660}),
            },
            {
                .dtype = ml::dtype::float16,
                .elements = pack<std::uint16_t>({0x3C00, 0xC000, 0x3555, 0x0400, 0x8000}),
                .expected = words_of<float>({1.0F, -2.0F, 0x1.554p-2F, 0x1p-14F, -0.0F}),
            },
            {
                .dtype = ml::dtype::bfloat16,
                .elements = pack<std::uint16_t>({0x3F80, 0xC040, 0x4049, 0x0000, 0x8000}),
                .expected = words_of<float>({1.0F, -3.0F, std::bit_cast<float>(0x40490000U), 0.0F, -0.0F}),
            },
            {
                .dtype = ml::dtype::int32,
                .elements =
                    pack<std::int32_t>({0, 1, -1, std::numeric_limits<std::int32_t>::min(), 123456789}),
                .expected =
                    words_of<std::int32_t>({0, 1, -1, std::numeric_limits<std::int32_t>::min(), 123456789}),
            },
            {
                .dtype = ml::dtype::uint32,
                .elements = pack<std::uint32_t>({0, 1, 0xFFFFFFFF, 0x80000000}),
                .expected = words_of<std::uint32_t>({0, 1, 0xFFFFFFFF, 0x80000000}),
            },
            {
                .dtype = ml::dtype::float32,
                .elements = pack<float>({1.0F, -2.5F, 0.0F, std::numeric_limits<float>::infinity()}),
                .expected = words_of<float>({1.0F, -2.5F, 0.0F, std::numeric_limits<float>::infinity()}),
            },
            {
                .dtype = ml::dtype::complex64,
                .elements = pack<std::array<float, 2>>({{1.0F, -2.0F}, {0.5F, 3.0F}}),
                .expected = words_of<std::array<float, 2>>({{1.0F, -2.0F}, {0.5F, 3.0F}}),
            },
            {
                .dtype = ml::dtype::float64,
                .elements = pack<double>({1.0, -2.5, 0x1.123456789ABCDp+100}),
                .expected = words_of<double>({1.0, -2.5, 0x1.123456789ABCDp+100}),
            },
            {
                .dtype = ml::dtype::int64,
                .elements = pack<std::int64_t>({-1, 0x123456789, std::numeric_limits<std::int64_t>::min()}),
                .expected =
                    words_of<std::int64_t>({-1, 0x123456789, std::numeric_limits<std::int64_t>::min()}),
            },
            {
                .dtype = ml::dtype::uint64,
                .elements = pack<std::uint64_t>({0, 0xFFFFFFFF00000001, 0x0123456789ABCDEF}),
                .expected = words_of<std::uint64_t>({0, 0xFFFFFFFF00000001, 0x0123456789ABCDEF}),
            },
        };

        for (const auto& entry : cases) {
            const auto decoded = decode(device(), entry.elements, entry.dtype);
            ASSERT_TRUE(decoded) << decoded.error();
            EXPECT_EQ(*decoded, entry.expected) << ml::to_string(entry.dtype);
        }
    }

    TEST_F(ml_vk_loaders, half_bfloat16_and_float8_loaders_give_known_values) {
        struct known_case {
            ml::dtype dtype;
            packed elements;
            std::vector<float> values;
        };

        make_device();
        if (!ready()) {
            return;
        }

        const auto infinity = std::numeric_limits<float>::infinity();
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        const auto cases = std::vector<known_case>{
            {
                .dtype = ml::dtype::float16,
                .elements = pack<std::uint16_t>({0x3C00, 0x0001, 0x7BFF, 0xFC00}),
                .values = {1.0F, 0x1p-24F, 65504.0F, -infinity},
            },
            {
                .dtype = ml::dtype::bfloat16,
                .elements = pack<std::uint16_t>({0x3F80, 0x0001, 0x7F7F, 0xFF80, 0x7FC0}),
                .values = {1.0F, 0x1p-133F, 0x1.FEp127F, -infinity, nan},
            },
            {
                .dtype = ml::dtype::float8_e4m3,
                .elements = pack<std::uint8_t>({0x38, 0x7E, 0x01, 0x7F}),
                .values = {1.0F, 448.0F, 0x1p-9F, nan},
            },
            {
                .dtype = ml::dtype::float8_e5m2,
                .elements = pack<std::uint8_t>({0x3C, 0x7B, 0x01, 0x7C}),
                .values = {1.0F, 57344.0F, 0x1p-16F, infinity},
            },
            {
                .dtype = ml::dtype::float8_e4m3fnuz,
                .elements = pack<std::uint8_t>({0x40, 0x7F, 0x80}),
                .values = {1.0F, 240.0F, nan},
            },
            {
                .dtype = ml::dtype::float8_e5m2fnuz,
                .elements = pack<std::uint8_t>({0x40, 0x7F, 0x80}),
                .values = {1.0F, 57344.0F, nan},
            },
        };

        for (const auto& entry : cases) {
            const auto decoded = decode(device(), entry.elements, entry.dtype);
            ASSERT_TRUE(decoded) << decoded.error();

            const auto values = *decoded | std::views::transform([](const loaded& result) -> float {
                return std::bit_cast<float>(result[0]);
            }) | std::ranges::to<std::vector>();
            EXPECT_TRUE(std::ranges::equal(values, entry.values,
                                           [](float actual, float expected) -> bool {
                                               return (std::bit_cast<std::uint32_t>(actual) ==
                                                       std::bit_cast<std::uint32_t>(expected)) ||
                                                      (std::isnan(actual) && std::isnan(expected));
                                           }))
                << ml::to_string(entry.dtype) << " gave " << testing::PrintToString(values);
        }

        const auto complex =
            decode(device(), pack<std::array<float, 2>>({{1.5F, -0.25F}}), ml::dtype::complex64);
        ASSERT_TRUE(complex) << complex.error();
        const auto parts = std::bit_cast<std::array<float, 2>>(complex->front());
        EXPECT_EQ(parts, (std::array{1.5F, -0.25F}));
    }

    TEST_F(ml_vk_loaders, flat_and_elements_are_row_major) {
        make_device();
        if (!ready()) {
            return;
        }

        const auto count = 2U * 3U * 4U * 5U;
        const auto indices =
            std::views::iota(0U, count) |
            std::views::transform([](std::uint32_t position) -> std::array<std::uint32_t, 4> {
                return {position / 60, (position / 20) % 3, (position / 5) % 4, position % 5};
            }) |
            std::ranges::to<std::vector>();
        const auto expected =
            std::views::iota(0U, count) |
            std::views::transform([](std::uint32_t position) -> std::array<std::uint32_t, 4> {
                return {position / 20, position / 5, position, position};
            }) |
            std::ranges::to<std::vector>();

        const auto listed = upload(device(), std::as_bytes(std::span{indices}));
        const auto positions = storage(device(), count * sizeof(std::array<std::uint32_t, 4>), "positions");
        const auto counted = storage(device(), sizeof(std::uint32_t), "counted");
        ASSERT_TRUE(listed) << listed.error();
        ASSERT_TRUE(positions) << positions.error();
        ASSERT_TRUE(counted) << counted.error();

        const auto set =
            shaders::index::set_0{.indices = *listed, .positions = *positions, .counts = *counted};
        const auto shaped = experimental::tensor_block{.rank = 4, .extents = {2, 3, 4, 5}};
        const auto ran = run(device(), shaders::index::compute(), set,
                             std::bit_cast<shaders::index::constants>(shaped), count);
        ASSERT_TRUE(ran) << ran.error();
        const auto flats = read<std::array<std::uint32_t, 4>>(*positions);
        EXPECT_EQ(flats, expected);
        EXPECT_EQ(read<std::uint32_t>(*counted), std::vector<std::uint32_t>{count});

        const auto scalar = run(device(), shaders::index::compute(), set,
                                std::bit_cast<shaders::index::constants>(experimental::tensor_block{}), 1);
        ASSERT_TRUE(scalar) << scalar.error();
        EXPECT_EQ(read<std::uint32_t>(*counted), std::vector<std::uint32_t>{1});
    }

    TEST_F(ml_vk_loaders, a_packed_block_reads_through_the_whole_buffer) {
        make_device();
        if (!ready()) {
            return;
        }

        const auto first = pack<std::int16_t>({1, 2, 3});
        const auto second = pack<std::int16_t>({-4, 5, -6, 7, -8});
        const auto offset = std::max<std::uint64_t>(device().limits().minStorageBufferOffsetAlignment, 8);
        auto buffer = upload(device(), second.bytes, offset);
        ASSERT_TRUE(buffer) << buffer.error();
        ASSERT_TRUE(buffer->write(first.bytes));

        const auto alone =
            decode(device(), {*buffer, offset, buffer->size() - offset}, 0, second.count, ml::dtype::int16);
        const auto whole =
            decode(device(), *buffer, static_cast<std::uint32_t>(offset / 4), second.count, ml::dtype::int16);
        ASSERT_TRUE(alone) << alone.error();
        ASSERT_TRUE(whole) << whole.error();
        EXPECT_EQ(*alone, words_of<std::int32_t>({-4, 5, -6, 7, -8}));
        EXPECT_EQ(*whole, *alone);
    }

    TEST_F(ml_vk_loaders, typed_loaders_read_what_the_bits_loaders_read) {
        compare_where_supported(std::to_array<typed_case>({
            {
                .type = "half",
                .features =
                    {
                        gpu::vk::feature::storage_buffer16_bit_access,
                        gpu::vk::feature::uniform_and_storage_buffer16_bit_access,
                        gpu::vk::feature::shader_float16,
                    },
                .elements = pack<std::uint16_t>({0x3C00, 0xC000, 0x3555, 0x7BFF, 0x8400}),
                .read = read_typed<shaders::typed_float16::set_0, shaders::typed_float16::compute>,
            },
            {
                .type = "int8_t",
                .features =
                    {
                        gpu::vk::feature::storage_buffer8_bit_access,
                        gpu::vk::feature::uniform_and_storage_buffer8_bit_access,
                        gpu::vk::feature::shader_int8,
                    },
                .elements = pack<std::int8_t>({-128, -1, 0, 1, 127, 42}),
                .read = read_typed<shaders::typed_int8::set_0, shaders::typed_int8::compute>,
            },
            {
                .type = "uint16_t",
                .features =
                    {
                        gpu::vk::feature::storage_buffer16_bit_access,
                        gpu::vk::feature::uniform_and_storage_buffer16_bit_access,
                        gpu::vk::feature::shader_int16,
                    },
                .elements = pack<std::uint16_t>({0x0000, 0x0001, 0x8000, 0xFFFF, 0x1234}),
                .read = read_typed<shaders::typed_uint16::set_0, shaders::typed_uint16::compute>,
            },
            {
                .type = "int64_t",
                .features = {gpu::vk::feature::shader_int64},
                .elements = pack<std::int64_t>({-1, 0x123456789, std::numeric_limits<std::int64_t>::min()}),
                .read = read_typed<shaders::typed_int64::set_0, shaders::typed_int64::compute>,
            },
            {
                .type = "double",
                .features = {gpu::vk::feature::shader_float64},
                .elements = pack<double>({1.0, -2.5, 1e300, 0.1}),
                .read = read_typed<shaders::typed_float64::set_0, shaders::typed_float64::compute>,
            },
        }));
    }

    TEST_F(ml_vk_loaders, bfloat16_and_float8_storage_shaders_are_valid_spirv) {
        const auto bfloat16 = shaders::wide_bfloat16::compute();
        const auto e4m3 = shaders::wide_float8_e4m3::compute();
        const auto e5m2 = shaders::wide_float8_e5m2::compute();

        EXPECT_TRUE(bfloat16) << bfloat16.error();
        EXPECT_TRUE(e4m3) << e4m3.error();
        EXPECT_TRUE(e5m2) << e5m2.error();
    }

    TEST_F(ml_vk_loaders, bfloat16_and_float8_storage_runs_where_the_device_has_it) {
        compare_where_supported(std::to_array<typed_case>({
            {
                .type = "BFloat16",
                .features =
                    std::ranges::to<std::vector>(*vk::features(ml::dtype::bfloat16, vk::level::storage)),
                .elements = pack<std::uint16_t>({0x3F80, 0xC040, 0x4049, 0x7F7F}),
                .read = read_typed<shaders::wide_bfloat16::set_0, shaders::wide_bfloat16::compute>,
            },
            {
                .type = "FloatE4M3",
                .features =
                    std::ranges::to<std::vector>(*vk::features(ml::dtype::float8_e4m3, vk::level::storage)),
                .elements = pack<std::uint8_t>({0x38, 0xC0, 0x7E, 0x08}),
                .read = read_typed<shaders::wide_float8_e4m3::set_0, shaders::wide_float8_e4m3::compute>,
            },
            {
                .type = "FloatE5M2",
                .features =
                    std::ranges::to<std::vector>(*vk::features(ml::dtype::float8_e5m2, vk::level::storage)),
                .elements = pack<std::uint8_t>({0x3C, 0xC0, 0x7B, 0x04}),
                .read = read_typed<shaders::wide_float8_e5m2::set_0, shaders::wide_float8_e5m2::compute>,
            },
        }));
    }

    TEST_F(ml_vk_loaders, the_run_time_compiler_finds_the_module_on_a_search_path) {
        const auto* const sdk = std::getenv("REI_GPU_VK_SDK");
        const auto* const bits = std::getenv("REI_ML_TESTS_BITS_SLANG");
        ASSERT_NE(sdk, nullptr) << "REI_GPU_VK_SDK should point to the Vulkan SDK";
        ASSERT_NE(bits, nullptr) << "REI_ML_TESTS_BITS_SLANG should point to bits.slang";

        const auto root = std::filesystem::current_path();
        const auto compiler = gpu::vk::shader_compiler{{
            .library = std::filesystem::path{sdk} / sdk_libraries,
            .search_paths = {root},
        }};
        const auto compiled = compiler.load(root / bits);
        ASSERT_TRUE(compiled) << compiled.error();
        EXPECT_EQ(compiled->entry_point(), "bits");
    }
} // namespace rei::ml::tests
