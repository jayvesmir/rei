#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/mapped_file.hpp"
#include "rei/core/tests.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/bench.hpp"
#include "rei/ml/tests/loaders/typed_float16.hpp"
#include "rei/ml/tests/pipeline/decode.hpp"
#include "rei/ml/vk.hpp"

namespace rei::ml::tests {
    namespace {
        namespace experimental = vk::experimental;
        namespace safetensors = formats::safetensors;

        using ml_pipeline = vulkan;

        struct written {
            std::string name;
            ml::dtype dtype;
            ml::shape shape;
            std::vector<float> values;
        };

        auto encoded(const written& tensor) -> std::expected<ml::tensor, rei::error> {
            if (tensor.dtype == ml::dtype::uint8) {
                return ml::tensor::make(tensor.dtype, tensor.shape,
                                        tensor.values | std::views::transform([](float value) -> std::byte {
                                            return std::byte{static_cast<std::uint8_t>(value)};
                                        }) | std::ranges::to<std::vector>());
            }

            return ml::tensor::make(ml::dtype::float32, tensor.shape,
                                    std::as_bytes(std::span{tensor.values}) | std::ranges::to<std::vector>())
                .and_then([&](const ml::tensor& floats) -> std::expected<ml::tensor, rei::error> {
                    return ml::convert(floats.view(), tensor.dtype);
                });
        }

        template <ml::element ValueType> auto values_in(const ml::tensor& tensor) -> std::vector<ValueType> {
            return tensor.values<ValueType>().value_or(std::span<const ValueType>{}) |
                   std::ranges::to<std::vector>();
        }

        auto make_pipeline(const gpu::vk::device& device,
                           const std::expected<gpu::vk::shader, rei::error>& shader,
                           std::vector<gpu::vk::set_binding> bindings, std::uint32_t push_constant_size)
            -> std::expected<gpu::vk::compute_pipeline, rei::error> {
            if (!shader) {
                return std::unexpected(shader.error());
            }

            return gpu::vk::set_layout::make(device, {.bindings = std::move(bindings), .pushed = true})
                .and_then([&](const gpu::vk::set_layout& layout)
                              -> std::expected<gpu::vk::compute_pipeline, rei::error> {
                    return gpu::vk::compute_pipeline::make(device,
                                                           {
                                                               .shader = *shader,
                                                               .sets = {layout},
                                                               .push_constant_size = push_constant_size,
                                                           });
                });
        }

        template <typename ConstantsType>
        auto run(const gpu::vk::device& device, const gpu::vk::compute_pipeline& pipeline,
                 std::span<const gpu::vk::descriptor> descriptors, const ConstantsType& constants,
                 std::uint32_t groups) -> std::expected<void, rei::error> {
            const auto queue = device.queue();
            auto commands = queue.record("ml_pipeline");
            {
                auto pass = commands.compute();
                pass.bind(pipeline);
                pass.push_descriptors(0, descriptors);
                pass.push_constants(constants);
                pass.dispatch(groups);
            }

            return queue.submit(std::move(commands))
                .and_then([&](gpu::vk::ticket ticket) -> std::expected<void, rei::error> {
                    return device.wait(ticket);
                });
        }

        auto decode(const gpu::vk::device& device, const gpu::vk::compute_pipeline& pipeline,
                    const experimental::tensor_view& source, const gpu::vk::descriptor& words,
                    const experimental::tensor_block& block) -> std::expected<ml::tensor, rei::error> {
            const auto decoded =
                experimental::tensor::make(device, {.dtype = ml::dtype::float32, .shape = source.shape()});
            if (!decoded) {
                return std::unexpected(decoded.error());
            }

            const auto output = decoded->view();
            const auto constants = shaders::decode::constants{
                .source = std::bit_cast<shaders::decode::tensor>(block),
                .loader = std::to_underlying(source.dtype()),
            };
            const auto width = shaders::decode::local_size.width;
            const auto groups = static_cast<std::uint32_t>((*source.shape().elements() + width - 1) / width);

            return run(device, pipeline, std::array{words, output.descriptor(1)}, constants, groups)
                .and_then([&] -> std::expected<ml::tensor, rei::error> {
                    return experimental::read(device, output);
                });
        }
    } // namespace

    TEST_F(ml_pipeline, a_written_file_is_opened_uploaded_read_by_a_shader_and_read_back) {
        const auto tensors = std::to_array<written>({
            {
                .name = "layer.bias",
                .dtype = ml::dtype::float16,
                .shape = {5, 3},
                .values =
                    {
                        0.5F,
                        -1.25F,
                        3.0F,
                        0.0F,
                        65504.0F,
                        -2.0F,
                        0.375F,
                        1024.0F,
                        -0.0625F,
                        7.5F,
                        0x1p-14F,
                        0x1p-24F,
                        -100.0F,
                        42.0F,
                        0.75F,
                    },
            },
            {
                .name = "layer.scale",
                .dtype = ml::dtype::float32,
                .shape = {5},
                .values = {0.25F, -3.5F, 1e-3F, 6.0e4F, 1.0F},
            },
            {
                .name = "layer.weight",
                .dtype = ml::dtype::uint8,
                .shape = {5, 80},
                .values = std::views::iota(0U, 400U) |
                          std::views::transform([](std::uint32_t index) -> float {
                              return static_cast<float>(((index * 37) + 11) % 256);
                          }) |
                          std::ranges::to<std::vector>(),
            },
        });
        auto source = ml::model{};
        for (const auto& tensor : tensors) {
            auto made = encoded(tensor);
            ASSERT_TRUE(made) << tensor.name << ": " << made.error();
            ASSERT_TRUE(source.add(tensor.name, *std::move(made)));
        }

        const auto file = std::filesystem::path{::testing::TempDir()} / "ml_pipeline.safetensors";
        const auto saved = safetensors::save(file, source);
        ASSERT_TRUE(saved) << saved.error();
        const auto serialized = safetensors::serialize(source);
        ASSERT_TRUE(serialized) << serialized.error();
        const auto written_bytes = core::mapped_file::open(file);
        ASSERT_TRUE(written_bytes) << written_bytes.error();
        EXPECT_EQ(written_bytes->bytes() | std::ranges::to<std::vector>(), *serialized);

        const auto opened = safetensors::open(file);
        ASSERT_TRUE(opened) << opened.error();

        make_device();
        if (!ready()) {
            return;
        }

        const auto largest = std::ranges::max(
            opened->entries() | std::views::transform([](const ml::model::entry& entry) -> std::uint64_t {
                return entry.tensor.bytes().size();
            }));
        const auto uploaded = experimental::upload(device(), *opened, {.buffer_size = largest});
        ASSERT_TRUE(uploaded) << uploaded.error();
        EXPECT_GT(uploaded->buffers().size(), 1U);
        EXPECT_TRUE(
            std::ranges::any_of(uploaded->entries(), [](const experimental::model::entry& entry) -> bool {
                return entry.tensor.offset() != 0;
            }));

        const auto pipeline =
            make_pipeline(device(), shaders::decode::compute(), shaders::decode::set_0::bindings(),
                          sizeof(shaders::decode::constants));
        ASSERT_TRUE(pipeline) << pipeline.error();

        for (const auto& tensor : tensors) {
            const auto found = uploaded->find(tensor.name);
            ASSERT_TRUE(found) << tensor.name;
            const auto& view = found->get();
            const auto packed = view.packed_block();
            const auto own = view.block();
            ASSERT_TRUE(packed && own) << tensor.name;

            const auto whole =
                decode(device(), *pipeline, view, gpu::vk::descriptor{0, view.buffer()}, *packed);
            const auto alone = decode(device(), *pipeline, view, view.descriptor(0), *own);
            ASSERT_TRUE(whole) << tensor.name << ": " << whole.error();
            ASSERT_TRUE(alone) << tensor.name << ": " << alone.error();
            EXPECT_EQ(values_in<float>(*whole), tensor.values) << tensor.name << " through its whole buffer";
            EXPECT_EQ(values_in<float>(*alone), tensor.values) << tensor.name << " through its own range";
        }
    }

    TEST_F(ml_pipeline, a_device_made_from_the_feature_lists_runs_a_typed_loader) {
        const auto storage = vk::features(ml::dtype::float16, vk::level::storage);
        ASSERT_TRUE(storage);
        make_device({.prefer = *storage | std::ranges::to<std::vector>()});
        if (!ready()) {
            return;
        }
        if (!vk::support(device(), ml::dtype::float16).storage) {
            GTEST_SKIP() << "the device lacks a feature of float16 storage";
        }

        const auto tensors = std::to_array<written>({
            {.name = "first", .dtype = ml::dtype::float16, .shape = {3}, .values = {2.0F, 4.0F, 8.0F}},
            {
                .name = "second",
                .dtype = ml::dtype::float16,
                .shape = {2, 3},
                .values = {1.0F, -2.0F, 0x1.554p-2F, 65504.0F, -0x1p-14F, 0x1p-24F},
            },
        });
        auto source = ml::model{};
        for (const auto& tensor : tensors) {
            auto made = encoded(tensor);
            ASSERT_TRUE(made) << tensor.name << ": " << made.error();
            ASSERT_TRUE(source.add(tensor.name, *std::move(made)));
        }
        const auto uploaded = experimental::upload(device(), source);
        ASSERT_TRUE(uploaded) << uploaded.error();

        const auto found = uploaded->find("second");
        ASSERT_TRUE(found);
        const auto& halves = found->get();
        const auto block = halves.packed_block();
        ASSERT_TRUE(block) << block.error();
        EXPECT_NE(halves.offset(), 0U);

        const auto count = *halves.shape().elements();
        const auto typed =
            experimental::tensor::make(device(), {.dtype = ml::dtype::uint32, .shape = {count, 2}});
        const auto bits =
            experimental::tensor::make(device(), {.dtype = ml::dtype::uint32, .shape = {count, 2}});
        ASSERT_TRUE(typed) << typed.error();
        ASSERT_TRUE(bits) << bits.error();

        const auto pipeline = make_pipeline(device(), shaders::typed_float16::compute(),
                                            shaders::typed_float16::set_0::bindings(),
                                            sizeof(shaders::typed_float16::constants));
        ASSERT_TRUE(pipeline) << pipeline.error();

        const auto typed_view = typed->view();
        const auto bits_view = bits->view();
        const auto set = shaders::typed_float16::set_0{
            .values = halves.buffer(),
            .words = halves.buffer(),
            .typed = typed_view.buffer(),
            .bits = bits_view.buffer(),
        };
        const auto width = shaders::typed_float16::local_size.width;
        const auto ran = run(device(), *pipeline, set.descriptors(),
                             std::bit_cast<shaders::typed_float16::constants>(*block),
                             static_cast<std::uint32_t>((count + width - 1) / width));
        ASSERT_TRUE(ran) << ran.error();

        auto expected = std::vector<std::uint32_t>{};
        for (const auto value : tensors[1].values) {
            expected.push_back(std::bit_cast<std::uint32_t>(value));
            expected.push_back(0);
        }
        const auto typed_words = experimental::read(device(), typed_view);
        const auto bits_words = experimental::read(device(), bits_view);
        ASSERT_TRUE(typed_words) << typed_words.error();
        ASSERT_TRUE(bits_words) << bits_words.error();
        EXPECT_EQ(values_in<std::uint32_t>(*typed_words), expected);
        EXPECT_EQ(values_in<std::uint32_t>(*bits_words), expected);
    }
} // namespace rei::ml::tests
