#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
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
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk.hpp"

namespace rei::ml::tests {
    namespace {
        using ml_vk = vulkan;
        using gpu::vk::feature;

        auto filled(ml::dtype dtype, ml::shape shape, std::uint8_t seed) -> ml::tensor {
            auto made = *ml::tensor::make(dtype, std::move(shape));
            auto value = seed;
            for (auto& byte : made.bytes()) {
                byte = std::byte{value};
                value = static_cast<std::uint8_t>((value * 5) + 1);
            }

            return made;
        }

        auto range_of(const vk::tensor_view& tensor) -> std::uint64_t {
            return std::max<std::uint64_t>(4, ((tensor.size() + 3) / 4) * 4);
        }

        auto names_of(const vk::model& model) -> std::vector<std::string> {
            return model.entries() | std::views::transform(&vk::model::entry::name) |
                   std::ranges::to<std::vector<std::string>>();
        }

        template <typename ValueType>
        auto has_error(const std::expected<ValueType, rei::error>& result, ml::error_code expected)
            -> testing::AssertionResult {
            if (result) {
                return testing::AssertionFailure() << "it succeeded";
            }
            if (result.error().code() != expected) {
                return testing::AssertionFailure() << "unexpected error " << result.error();
            }

            return testing::AssertionSuccess();
        }

        auto reads_back(const gpu::vk::device& device, const vk::tensor_view& tensor,
                        const ml::tensor_view& expected) -> testing::AssertionResult {
            const auto read = vk::read(device, tensor);
            if (!read) {
                return testing::AssertionFailure() << read.error();
            }
            if (read->dtype() != expected.dtype() || read->shape() != expected.shape()) {
                return testing::AssertionFailure() << std::format("read {} back as {}", expected, *read);
            }

            const auto bytes = read->bytes();
            const auto differs = std::ranges::mismatch(bytes, expected.bytes()).in1;
            if (differs != bytes.end()) {
                return testing::AssertionFailure() << std::format("{} reads back different from byte {}",
                                                                  expected, differs - bytes.begin());
            }

            return testing::AssertionSuccess();
        }
    } // namespace

    TEST_F(ml_vk, uploads_every_dtype_and_reads_the_same_bytes_back) {
        make_device();
        if (!ready()) {
            return;
        }

        auto source = ml::model{};
        for (auto index = std::uint8_t{}; index <= std::to_underlying(ml::dtype::uint64); index++) {
            const auto dtype = static_cast<ml::dtype>(index);
            ASSERT_TRUE(source.add(std::string{ml::to_string(dtype)},
                                   filled(dtype, ml::bits(dtype) < 8 ? ml::shape{4} : ml::shape{3}, index)));
        }
        ASSERT_TRUE(source.add("empty", filled(ml::dtype::float32, {0, 5}, 0)));

        const auto uploaded = vk::upload(device(), source);
        ASSERT_TRUE(uploaded) << uploaded.error();
        ASSERT_EQ(uploaded->entries().size(), source.entries().size());

        for (const auto& entry : source.entries()) {
            const auto found = uploaded->find(entry.name);
            ASSERT_TRUE(found) << entry.name;
            EXPECT_TRUE(reads_back(device(), *found, entry.tensor)) << entry.name;
        }
    }

    TEST_F(ml_vk, packs_at_the_devices_alignment_and_splits_at_the_buffer_size) {
        make_device();
        if (!ready()) {
            return;
        }

        auto source = ml::model{};
        for (auto index = std::uint8_t{}; index < 24; index++) {
            ASSERT_TRUE(source.add(std::format("tensor.{:02}", index),
                                   filled(ml::dtype::uint8, {(index * 13U) % 70}, index)));
        }

        constexpr auto limit = std::uint64_t{256};
        const auto uploaded = vk::upload(device(), source, {.buffer_size = limit});
        ASSERT_TRUE(uploaded) << uploaded.error();

        const auto unit = std::max<std::uint64_t>(device().limits().minStorageBufferOffsetAlignment, 8);
        const auto entries = uploaded->entries();
        EXPECT_GT(uploaded->buffers().size(), 1U);
        for (const auto& buffer : uploaded->buffers()) {
            EXPECT_LE(buffer.size(), limit);
        }

        for (auto index = 0uz; index < entries.size(); index++) {
            const auto& [name, tensor] = entries[index];
            const auto block = tensor.block();
            const auto packed = tensor.packed_block();
            ASSERT_TRUE(block && packed) << name;
            EXPECT_EQ(tensor.offset() % unit, 0U) << name;
            EXPECT_LE(tensor.offset() + range_of(tensor), tensor.buffer().size()) << name;
            EXPECT_EQ(block->offset, 0U) << name;
            EXPECT_EQ(packed->offset * std::uint64_t{4}, tensor.offset()) << name;
            EXPECT_EQ(packed->rank, 1U) << name;
            EXPECT_EQ(packed->extents[0], tensor.size()) << name;

            if (index == 0) {
                continue;
            }

            const auto& previous = entries[index - 1].tensor;
            if (previous.buffer().handle() == tensor.buffer().handle()) {
                EXPECT_GE(tensor.offset(), previous.offset() + range_of(previous)) << name;
            } else {
                EXPECT_EQ(tensor.offset(), 0U) << name;
                EXPECT_GT((((previous.buffer().size() + unit - 1) / unit) * unit) + range_of(tensor), limit)
                    << name;
            }
        }

        const auto layout = gpu::vk::set_layout::make(
            device(), {
                          .bindings =
                              {
                                  {
                                      .binding = 0,
                                      .type = gpu::vk::descriptor_type::storage_buffer,
                                      .count = static_cast<std::uint32_t>(entries.size()),
                                  },
                              },
                      });
        ASSERT_TRUE(layout) << layout.error();
        auto set = gpu::vk::descriptor_set::make(device(), {.layout = *layout});
        ASSERT_TRUE(set) << set.error();

        auto descriptors = std::vector<gpu::vk::descriptor>{};
        for (auto index = 0uz; index < entries.size(); index++) {
            descriptors.push_back(entries[index].tensor.descriptor(0).at(static_cast<std::uint32_t>(index)));
        }
        const auto written = set->write(descriptors);
        EXPECT_TRUE(written) << written.error();

        EXPECT_TRUE(
            has_error(vk::upload(device(), source, {.buffer_size = 0}), ml::error_code::invalid_argument));
    }

    TEST_F(ml_vk, a_tensor_above_the_limit_fails_and_says_which) {
        make_device();
        if (!ready()) {
            return;
        }

        const auto name = std::string(20, 'a') + "\n\"\\" + std::string(41, 'b') + std::string(36, 'z');
        auto source = ml::model{};
        ASSERT_TRUE(source.add(name, filled(ml::dtype::uint8, {100}, 1)));
        ASSERT_TRUE(source.add("fits", filled(ml::dtype::uint8, {64}, 2)));

        const auto refused = vk::upload(device(), source, {.buffer_size = 64});
        ASSERT_TRUE(has_error(refused, ml::error_code::too_large));
        const auto& detail = refused.error().detail();
        EXPECT_TRUE(
            detail.contains("\"" + std::string(20, 'a') + "\\x{0a}\\\"\\\\" + std::string(41, 'b') + "\""))
            << detail;
        EXPECT_FALSE(detail.contains('\n')) << detail;

        const auto exact = vk::upload(device(), source, {.prefix = "fits", .buffer_size = 64});
        ASSERT_TRUE(exact) << exact.error();
        EXPECT_EQ(exact->buffers().size(), 1U);

        EXPECT_TRUE(
            has_error(vk::tensor::make(device(), {.dtype = ml::dtype::float32, .shape = {1ULL << 30}}),
                      ml::error_code::too_large));
    }

    TEST_F(ml_vk, stages_in_chunks_smaller_than_a_tensor) {
        make_device();
        if (!ready()) {
            return;
        }

        auto source = ml::model{};
        ASSERT_TRUE(source.add("large", filled(ml::dtype::uint8, {10'000}, 3)));
        for (auto index = std::uint8_t{}; index < 40; index++) {
            ASSERT_TRUE(source.add(std::format("small.{:02}", index),
                                   filled(ml::dtype::int16, {(index * 7U) % 60}, index)));
        }

        constexpr auto staging_size = std::uint64_t{4096};
        auto total = std::uint64_t{};
        for (const auto& entry : source.entries()) {
            total += entry.tensor.bytes().size();
        }

        const auto queue = device().queue();
        const auto before = queue.submit(queue.record("before"));
        ASSERT_TRUE(before) << before.error();
        const auto uploaded = vk::upload(device(), source, {.staging_size = staging_size});
        ASSERT_TRUE(uploaded) << uploaded.error();
        const auto after = queue.submit(queue.record("after"));
        ASSERT_TRUE(after) << after.error();
        ASSERT_TRUE(device().wait(*after));

        const auto submitted = after->value - before->value - 1;
        EXPECT_GE(submitted, (total + staging_size - 1) / staging_size);
        for (const auto& entry : source.entries()) {
            const auto found = uploaded->find(entry.name);
            ASSERT_TRUE(found) << entry.name;
            EXPECT_TRUE(reads_back(device(), *found, entry.tensor)) << entry.name;
        }

        EXPECT_TRUE(has_error(vk::upload(device(), ml::model{}, {.staging_size = 0}),
                              ml::error_code::invalid_argument));

        const auto longer = filled(ml::dtype::uint8, {vk::upload_options{}.staging_size + 3}, 6);
        const auto single = vk::upload(device(), longer.view(), "longer");
        ASSERT_TRUE(single) << single.error();
        EXPECT_TRUE(reads_back(device(), single->view(), longer.view()));
    }

    TEST_F(ml_vk, per_tensor_layout_gives_each_tensor_its_own_buffer) {
        make_device();
        if (!ready()) {
            return;
        }

        auto source = ml::model{};
        ASSERT_TRUE(source.add("bias", filled(ml::dtype::float32, {5}, 1)));
        ASSERT_TRUE(source.add("empty", filled(ml::dtype::float16, {0}, 2)));
        ASSERT_TRUE(source.add("mask", filled(ml::dtype::boolean, {3, 3}, 3)));
        ASSERT_TRUE(source.add("weight", filled(ml::dtype::bfloat16, {3, 5}, 4)));

        const auto uploaded = vk::upload(device(), source, {.layout = vk::layout::per_tensor});
        ASSERT_TRUE(uploaded) << uploaded.error();

        const auto entries = uploaded->entries();
        const auto buffers = uploaded->buffers();
        ASSERT_EQ(buffers.size(), entries.size());
        for (auto index = 0uz; index < entries.size(); index++) {
            const auto& [name, tensor] = entries[index];
            EXPECT_EQ(tensor.buffer().handle(), buffers[index].handle()) << name;
            EXPECT_EQ(tensor.offset(), 0U) << name;
            EXPECT_EQ(buffers[index].size(), range_of(tensor)) << name;
            EXPECT_TRUE(reads_back(device(), tensor, source.find(name)->get())) << name;
        }
    }

    TEST_F(ml_vk, uploads_only_the_selected_names_and_finds_them_by_name_and_prefix) {
        make_device();
        if (!ready()) {
            return;
        }

        auto source = ml::model{};
        auto seed = std::uint8_t{};
        const auto names = std::to_array<std::string_view>({
            "decoder.0.weight",
            "encoder.0.bias",
            "encoder.0.weight",
            "encoder.1.weight",
            "head.weight",
        });
        for (const auto name : names) {
            ASSERT_TRUE(source.add(std::string{name}, filled(ml::dtype::float32, {2, 2}, seed++)));
        }
        const auto weights = [](std::string_view name) -> bool { return name.ends_with(".weight"); };

        const auto prefixed = vk::upload(device(), source, {.prefix = "encoder."});
        ASSERT_TRUE(prefixed) << prefixed.error();
        EXPECT_EQ(names_of(*prefixed),
                  (std::vector<std::string>{"encoder.0.bias", "encoder.0.weight", "encoder.1.weight"}));

        const auto selected = vk::upload(device(), source, {.select = weights});
        ASSERT_TRUE(selected) << selected.error();
        const auto every_weight = std::vector<std::string>{
            "decoder.0.weight",
            "encoder.0.weight",
            "encoder.1.weight",
            "head.weight",
        };
        EXPECT_EQ(names_of(*selected), every_weight);

        const auto both = vk::upload(device(), source, {.prefix = "encoder.", .select = weights});
        ASSERT_TRUE(both) << both.error();
        EXPECT_EQ(names_of(*both), (std::vector<std::string>{"encoder.0.weight", "encoder.1.weight"}));

        const auto found = both->find("encoder.1.weight");
        ASSERT_TRUE(found);
        EXPECT_TRUE(reads_back(device(), *found, source.find("encoder.1.weight")->get()));
        EXPECT_FALSE(both->find("encoder.0.bias"));
        EXPECT_FALSE(both->find("decoder.0.weight"));
        EXPECT_FALSE(both->find("encoder."));

        const auto first = both->group("encoder.0.");
        ASSERT_EQ(first.size(), 1U);
        EXPECT_EQ(first.front().name, "encoder.0.weight");
        EXPECT_EQ(both->group("encoder.").size(), 2U);
        EXPECT_TRUE(both->group("head.").empty());

        const auto nothing = vk::upload(device(), source, {.prefix = "missing."});
        ASSERT_TRUE(nothing) << nothing.error();
        EXPECT_TRUE(nothing->entries().empty());
        EXPECT_TRUE(nothing->buffers().empty());
    }

    TEST_F(ml_vk, empty_tensors_are_made_copied_and_read_back) {
        make_device();
        if (!ready()) {
            return;
        }

        auto source = ml::model{};
        ASSERT_TRUE(source.add("values", filled(ml::dtype::float32, {2, 3}, 7)));
        ASSERT_TRUE(source.add("deep", filled(ml::dtype::uint8, {1, 2, 1, 2, 1, 2, 1, 2, 3}, 9)));
        const auto uploaded = vk::upload(device(), source);
        ASSERT_TRUE(uploaded) << uploaded.error();

        const auto values = uploaded->find("values");
        const auto deep = uploaded->find("deep");
        ASSERT_TRUE(values && deep);

        const auto output =
            vk::tensor::make(device(), {.dtype = ml::dtype::float32, .shape = {2, 3}, .name = "output"});
        const auto transposed = vk::tensor::make(device(), {.dtype = ml::dtype::float32, .shape = {3, 2}});
        const auto integers = vk::tensor::make(device(), {.dtype = ml::dtype::int32, .shape = {2, 3}});
        ASSERT_TRUE(output) << output.error();
        ASSERT_TRUE(transposed) << transposed.error();
        ASSERT_TRUE(integers) << integers.error();

        const auto queue = device().queue();
        auto commands = queue.record("copy");
        EXPECT_TRUE(vk::copy(commands, *values, output->view()));
        EXPECT_TRUE(
            has_error(vk::copy(commands, *values, transposed->view()), ml::error_code::shape_mismatch));
        EXPECT_TRUE(has_error(vk::copy(commands, *values, integers->view()), ml::error_code::shape_mismatch));

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));
        EXPECT_TRUE(reads_back(device(), output->view(), source.find("values")->get()));

        const auto single = vk::upload(device(), source.find("values")->get(), "single");
        ASSERT_TRUE(single) << single.error();
        EXPECT_TRUE(reads_back(device(), single->view(), source.find("values")->get()));

        EXPECT_TRUE(reads_back(device(), *deep, source.find("deep")->get()));
        EXPECT_TRUE(has_error(deep->get().block(), ml::error_code::too_large));
        EXPECT_TRUE(has_error(deep->get().packed_block(), ml::error_code::too_large));

        const auto wide = vk::tensor::make(device(), {.dtype = ml::dtype::uint8, .shape = {0, 1ULL << 32}});
        ASSERT_TRUE(wide) << wide.error();
        EXPECT_TRUE(has_error(wide->view().block(), ml::error_code::too_large));
        EXPECT_TRUE(has_error(vk::tensor::make(device(), {.dtype = ml::dtype::float4, .shape = {3}}),
                              ml::error_code::shape_mismatch));
    }

    TEST_F(ml_vk, support_follows_the_features_the_device_enabled) {
        make_device();
        if (!ready()) {
            return;
        }

        const auto levels_of = [&](ml::dtype dtype) -> std::array<bool, 3> {
            const auto levels = vk::support(device(), dtype);
            return {levels.bits, levels.storage, levels.arithmetic};
        };
        EXPECT_EQ(levels_of(ml::dtype::float64), (std::array{true, false, false}));
        EXPECT_EQ(levels_of(ml::dtype::float16), (std::array{true, false, false}));
        EXPECT_EQ(levels_of(ml::dtype::float32), (std::array{true, true, true}));
        EXPECT_EQ(levels_of(ml::dtype::float4), (std::array{false, false, false}));

        auto source = ml::model{};
        for (const auto dtype :
             {ml::dtype::float64, ml::dtype::float16, ml::dtype::int8, ml::dtype::int16, ml::dtype::uint16}) {
            ASSERT_TRUE(source.add(std::string{ml::to_string(dtype)}, filled(dtype, {2}, 1)));
        }

        const auto wanted = vk::features(source, vk::level::arithmetic);
        auto sorted = wanted;
        auto expected = std::vector{
            feature::shader_float64,
            feature::shader_float16,
            feature::shader_int8,
            feature::shader_int16,
        };
        std::ranges::sort(sorted);
        std::ranges::sort(expected);
        EXPECT_EQ(sorted, expected);

        make_device({.prefer = wanted});
        if (!ready()) {
            return;
        }

        if (device().physical().type == gpu::vk::device_type::cpu) {
            EXPECT_TRUE(vk::support(device(), ml::dtype::float64).arithmetic);
            EXPECT_TRUE(vk::support(device(), ml::dtype::float16).arithmetic);
        }

        for (const auto& entry : source.entries()) {
            const auto dtype = entry.tensor.dtype();
            const auto needed = vk::features(dtype, vk::level::arithmetic);
            ASSERT_TRUE(needed) << entry.name;
            EXPECT_EQ(
                vk::support(device(), dtype).arithmetic,
                std::ranges::all_of(*needed, [&](feature asked) -> bool { return device().has(asked); }))
                << entry.name;
        }
    }

    TEST_F(ml_vk, narrows_float64_only_when_asked) {
        make_device();
        if (!ready()) {
            return;
        }

        auto doubles = *ml::tensor::make(ml::dtype::float64, {1001});
        const auto values = *doubles.values<double>();
        for (auto index = 0uz; index < values.size(); index++) {
            values[index] = 1.0 / static_cast<double>(index + 3);
        }
        values[0] = std::numeric_limits<double>::infinity();
        values[1] = 1e300;
        values[2] = std::numeric_limits<double>::quiet_NaN();
        values[3] = 1e-300;

        auto source = ml::model{};
        ASSERT_TRUE(source.add("doubles", std::move(doubles)));
        ASSERT_TRUE(source.add("longs", filled(ml::dtype::int64, {3}, 4)));
        const auto& original = source.find("doubles")->get();

        const auto kept = vk::upload(device(), source);
        ASSERT_TRUE(kept) << kept.error();
        EXPECT_TRUE(reads_back(device(), kept->find("doubles")->get(), original));

        const auto narrowed = vk::upload(device(), source, {.staging_size = 1002, .narrow_float64 = true});
        ASSERT_TRUE(narrowed) << narrowed.error();
        const auto converted = ml::convert(original, ml::dtype::float32);
        ASSERT_TRUE(converted) << converted.error();
        EXPECT_EQ(narrowed->find("doubles")->get().dtype(), ml::dtype::float32);
        EXPECT_TRUE(reads_back(device(), narrowed->find("doubles")->get(), converted->view()));
        EXPECT_TRUE(reads_back(device(), narrowed->find("longs")->get(), source.find("longs")->get()));
    }

    TEST_F(ml_vk, names_the_features_of_each_level_and_of_cooperative_matrices) {
        using listing = std::optional<std::vector<feature>>;

        struct row {
            ml::dtype dtype;
            listing bits{};
            listing storage{};
            listing arithmetic{};
        };

        const auto none = std::vector<feature>{};
        const auto int8_storage = std::vector{
            feature::storage_buffer8_bit_access,
            feature::uniform_and_storage_buffer8_bit_access,
            feature::shader_int8,
        };
        const auto int16_storage = std::vector{
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_int16,
        };
        const auto float16_storage = std::vector{
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_float16,
        };
        const auto bfloat16_storage =
            std::vector{feature::storage_buffer16_bit_access, feature::shader_b_float16_type_khr};
        const auto float8_storage =
            std::vector{feature::storage_buffer8_bit_access, feature::shader_float8_ext};
        const auto int8 = std::vector{feature::shader_int8};
        const auto int16 = std::vector{feature::shader_int16};
        const auto float16 = std::vector{feature::shader_float16};
        const auto int64 = std::vector{feature::shader_int64};
        const auto float64 = std::vector{feature::shader_float64};
        const auto rows = std::to_array<row>({
            {.dtype = ml::dtype::boolean, .bits = none, .storage = int8_storage, .arithmetic = none},
            {.dtype = ml::dtype::float4},
            {.dtype = ml::dtype::float6_e2m3},
            {.dtype = ml::dtype::float6_e3m2},
            {.dtype = ml::dtype::uint8, .bits = none, .storage = int8_storage, .arithmetic = int8},
            {.dtype = ml::dtype::int8, .bits = none, .storage = int8_storage, .arithmetic = int8},
            {.dtype = ml::dtype::float8_e5m2, .bits = none, .storage = float8_storage},
            {.dtype = ml::dtype::float8_e4m3, .bits = none, .storage = float8_storage},
            {.dtype = ml::dtype::float8_e8m0},
            {.dtype = ml::dtype::float8_e4m3fnuz, .bits = none},
            {.dtype = ml::dtype::float8_e5m2fnuz, .bits = none},
            {.dtype = ml::dtype::int16, .bits = none, .storage = int16_storage, .arithmetic = int16},
            {.dtype = ml::dtype::uint16, .bits = none, .storage = int16_storage, .arithmetic = int16},
            {.dtype = ml::dtype::float16, .bits = none, .storage = float16_storage, .arithmetic = float16},
            {.dtype = ml::dtype::bfloat16, .bits = none, .storage = bfloat16_storage},
            {.dtype = ml::dtype::int32, .bits = none, .storage = none, .arithmetic = none},
            {.dtype = ml::dtype::uint32, .bits = none, .storage = none, .arithmetic = none},
            {.dtype = ml::dtype::float32, .bits = none, .storage = none, .arithmetic = none},
            {.dtype = ml::dtype::complex64, .bits = none, .storage = none, .arithmetic = none},
            {.dtype = ml::dtype::float64, .bits = none, .storage = float64, .arithmetic = float64},
            {.dtype = ml::dtype::int64, .bits = none, .storage = int64, .arithmetic = int64},
            {.dtype = ml::dtype::uint64, .bits = none, .storage = int64, .arithmetic = int64},
        });

        const auto listed = [](std::optional<std::span<const feature>> found) -> listing {
            return found.transform([](std::span<const feature> list) -> std::vector<feature> {
                return {list.begin(), list.end()};
            });
        };
        for (const auto& expected : rows) {
            const auto dtype = expected.dtype;
            EXPECT_EQ(listed(vk::features(dtype, vk::level::bits)), expected.bits) << ml::to_string(dtype);
            EXPECT_EQ(listed(vk::features(dtype, vk::level::storage)), expected.storage)
                << ml::to_string(dtype);
            EXPECT_EQ(listed(vk::features(dtype, vk::level::arithmetic)), expected.arithmetic)
                << ml::to_string(dtype);
        }

        EXPECT_EQ(vk::component(ml::dtype::float16), gpu::vk::component_type::float16);
        EXPECT_EQ(vk::component(ml::dtype::bfloat16), gpu::vk::component_type::bfloat16);
        EXPECT_EQ(vk::component(ml::dtype::float8_e4m3), gpu::vk::component_type::float8_e4m3);
        EXPECT_FALSE(vk::component(ml::dtype::boolean));
        const auto float16_matrix = std::vector{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_float16,
        };
        const auto bfloat16_matrix = std::vector{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer16_bit_access,
            feature::shader_b_float16_type_khr,
            feature::shader_b_float16_cooperative_matrix_khr,
        };
        const auto float8_matrix = std::vector{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer8_bit_access,
            feature::shader_float8_ext,
            feature::shader_float8_cooperative_matrix_ext,
        };
        EXPECT_EQ(listed(vk::matrix_features(ml::dtype::float16)), float16_matrix);
        EXPECT_EQ(listed(vk::matrix_features(ml::dtype::bfloat16)), bfloat16_matrix);
        EXPECT_EQ(listed(vk::matrix_features(ml::dtype::float8_e4m3)), float8_matrix);
        EXPECT_FALSE(vk::matrix_features(ml::dtype::boolean));
    }
} // namespace rei::ml::tests
