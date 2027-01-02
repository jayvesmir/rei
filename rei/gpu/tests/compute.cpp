#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "spirv-tools/libspirv.hpp"
#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/tests/shaders/doubling.hpp"
#include "rei/gpu/tests/shaders/fill.hpp"
#include "rei/gpu/tests/shaders/increment.hpp"
#include "rei/gpu/tests/shaders/pinned.hpp"
#include "rei/gpu/tests/shaders/specialized.hpp"
#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"

namespace rei::gpu::tests {
    namespace {
        constexpr auto long_name_spirv = std::to_array<std::uint32_t>({
#include "rei/gpu/tests/shaders/long_name.comp.inc"
        });

        constexpr auto deep_array_spirv = std::to_array<std::uint32_t>({
#include "rei/gpu/tests/shaders/deep_array.comp.inc"
        });

        constexpr auto spirv_that_crashed_the_reflector = std::to_array<std::uint32_t>({
            0x07230203, 0x00010600, 0x000d000b, 0x0000007d, 0x00000000, 0x00020011, 0x00000001,
            0x00060011, 0x00000032, 0x2302030b, 0x01000600, 0x00000000, 0x00110000, 0x00010002,
            0x00110000, 0x00320006, 0x030b0000, 0x06002302, 0x00070100, 0x00000106, 0x07470000,
            0x00010600, 0x47000000, 0x000b534c, 0x74732e4c,
        });

        constexpr auto sharing_shader = std::string_view{R"(
            OpCapability Shader
            OpCapability Float16
            OpCapability PhysicalStorageBufferAddresses
            {0}
            OpExtension "SPV_KHR_physical_storage_buffer"
            OpMemoryModel PhysicalStorageBuffer64 GLSL450
            OpEntryPoint GLCompute %main "d" {1}
            {2}
            OpExecutionMode %main LocalSize 1 1 1
            OpDecorate %count SpecId 0
            %void = OpTypeVoid
            %body = OpTypeFunction %void
            %bool = OpTypeBool
            %uint = OpTypeInt 32 0
            %half = OpTypeFloat 16
            %pair = OpTypeVector %half 2
            %square = OpTypeMatrix %pair 2
            %pointer = OpTypePointer PhysicalStorageBuffer %uint
            %cell = OpTypeStruct %bool %square %pointer %pointer
            %count = OpSpecConstant %uint 3
            %formula = OpSpecConstantOp %uint IAdd %count %count
            %cells = OpTypeArray %cell %count
            %uncounted = OpTypeArray %cell %formula
            %to_cells = OpTypePointer Workgroup %cells
            %to_uncounted = OpTypePointer Workgroup %uncounted
            %first = OpVariable %to_cells Workgroup
            %100 = OpVariable %to_cells Workgroup
            %third = OpVariable %to_uncounted Workgroup
            %main = OpFunction %void None %body
            %start = OpLabel
            OpReturn
            OpFunctionEnd
        )"};

        template <typename PassType, typename ValueType>
        concept pushes = requires(PassType& pass, const ValueType& value) { pass.push_constants(value); };

        auto storage(const vk::device& device, std::string name, float value)
            -> std::expected<vk::buffer, rei::error> {
            auto buffer = vk::buffer::make(
                device, {
                            .size = 256 * sizeof(float),
                            .usage = vk::buffer_usage::storage_buffer | vk::buffer_usage::transfer_src,
                            .host = vk::host_access::read_write,
                            .name = std::move(name),
                        });
            if (!buffer) {
                return buffer;
            }

            const auto values = std::vector<float>(256, value);
            if (const auto written = buffer->write(std::as_bytes(std::span{values})); !written) {
                return std::unexpected(written.error());
            }

            return buffer;
        }
    } // namespace

    TEST(vulkan_shaders, valid_shaders_that_overran_the_reflector_are_reflected_or_refused) {
        const auto named = vk::shader::make(long_name_spirv);
        ASSERT_TRUE(named) << named.error();
        EXPECT_EQ(named->stage(), vk::shader_stage::compute);

        EXPECT_TRUE(has_error(vk::shader::make(deep_array_spirv), vk::error_code::invalid_spirv,
                              "SPIRV-Reflect refused the module: range exceeded"));
    }

    TEST(vulkan_shaders, an_entry_point_counts_the_memory_that_its_work_groups_share) {
        const auto shared_by = [](spv_target_env version, std::string_view layout, std::string_view interface,
                                  std::string_view other_entry) -> std::uint64_t {
            const auto text = std::format(sharing_shader, layout, interface, other_entry);
            auto words = std::vector<std::uint32_t>{};
            EXPECT_TRUE(spvtools::SpirvTools{version}.Assemble(
                text, &words, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS));
            const auto shader = vk::shader::make(words, "d");
            EXPECT_TRUE(shader) << shader.error();

            return shader ? shader->shared_memory() : 0;
        };

        constexpr auto bytes_of_three_cells = 3U * (4 + 8 + 8 + 8);
        constexpr auto listed = std::string_view{"%first %third"};
        constexpr auto another = std::string_view{R"(OpEntryPoint GLCompute %main "another")"};
        constexpr auto explicit_layout = std::string_view{R"(
            OpCapability WorkgroupMemoryExplicitLayoutKHR
            OpExtension "SPV_KHR_workgroup_memory_explicit_layout"
        )"};
        EXPECT_EQ(shared_by(SPV_ENV_UNIVERSAL_1_5, "", listed, ""), bytes_of_three_cells);
        EXPECT_EQ(shared_by(SPV_ENV_UNIVERSAL_1_5, explicit_layout, listed, ""), 0U);
        EXPECT_EQ(shared_by(SPV_ENV_UNIVERSAL_1_3, "", "", ""), 2 * bytes_of_three_cells);
        EXPECT_EQ(shared_by(SPV_ENV_UNIVERSAL_1_3, "", "", another), 0U);
    }

    TEST_F(vulkan, compute_passes_double_numbers_through_a_pushed_descriptor) {
        const auto queue = device().queue();
        const auto values = storage(device(), "numbers", 21.0f);
        ASSERT_TRUE(values) << values.error();

        const auto shader = shaders::doubling::compute();
        ASSERT_TRUE(shader) << shader.error();
        EXPECT_EQ(shader->stage(), vk::shader_stage::compute);
        EXPECT_EQ(shader->entry_point(), "main");
        EXPECT_EQ(shader->local_size().width, 64U);

        const auto layout = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::storage_buffer}},
                          .pushed = true,
                      });
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto groups = vk::buffer::make(device(), {
                                                     .size = 3 * sizeof(std::uint32_t),
                                                     .usage = vk::buffer_usage::indirect_buffer,
                                                     .host = vk::host_access::write,
                                                     .name = "groups",
                                                 });
        ASSERT_TRUE(groups) << groups.error();
        const auto counts = std::array<std::uint32_t, 3>{256 / 64, 1, 1};
        ASSERT_TRUE(groups->write(std::as_bytes(std::span{counts})));

        auto commands = queue.record("double");
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(0, {{0, *values}});
            pass.dispatch(256 / 64);
        }
        {
            auto pass = commands.compute({.name = "again"});
            pass.bind(*pipeline);
            pass.push_descriptors(0, {{0, *values}});
            pass.dispatch_indirect(*groups);
        }

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        EXPECT_EQ(read<float>(*values), std::vector<float>(256, 84.0f));
        EXPECT_EQ(
            take_trace(),
            (std::vector<std::string>{
                "double: compute: barrier memory: earlier work → compute",
                "double: compute again: barrier memory: compute writes → later work; memory: earlier work → "
                "compute",
                "double: end: barrier memory: compute writes → later work",
                "submit double: ticket 1",
            }));
    }

    TEST_F(vulkan, an_indirect_dispatch_waits_for_the_dispatch_in_its_pass_that_wrote_its_arguments) {
        const auto queue = device().queue();
        const auto values = storage(device(), "values", 21.0f);
        auto groups = vk::buffer::make(
            device(), {
                          .size = 256 * sizeof(std::uint32_t),
                          .usage = vk::buffer_usage::storage_buffer | vk::buffer_usage::indirect_buffer,
                          .host = vk::host_access::write,
                          .name = "groups",
                      });
        ASSERT_TRUE(values) << values.error();
        ASSERT_TRUE(groups) << groups.error();
        const auto none = std::vector<std::uint32_t>(256, 0);
        ASSERT_TRUE(groups->write(std::as_bytes(std::span{none})));

        const auto shader = shaders::doubling::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::storage_buffer}},
                          .pushed = true,
                      });
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto commands = queue.record("driven");
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(0, {{0, *groups}});
            pass.dispatch(256 / 64);
            pass.push_descriptors(0, {{0, *values}});
            pass.dispatch(256 / 64);
            pass.dispatch_indirect(*groups);
        }

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        EXPECT_EQ(read<float>(*values), std::vector<float>(256, 42.0f));
        EXPECT_EQ(take_trace(), (std::vector<std::string>{
                                    "driven: compute: barrier memory: earlier work → compute",
                                    "driven: compute: barrier memory: compute writes → compute",
                                    "driven: compute: barrier memory: compute writes → indirect compute",
                                    "driven: end: barrier memory: compute writes → later work",
                                    "submit driven: ticket 1",
                                }));
    }

    TEST_F(vulkan, dispatches_that_depend_on_each_other_are_ordered_unless_the_pass_is_concurrent) {
        const auto queue = device().queue();
        const auto first = storage(device(), "first", 1.0f);
        const auto second = storage(device(), "second", 0.0f);
        const auto third = storage(device(), "third", 0.0f);
        const auto before = vk::buffer::make(device(), {
                                                           .size = 256 * sizeof(float),
                                                           .usage = vk::buffer_usage::transfer_dst,
                                                           .host = vk::host_access::read_write,
                                                           .name = "before",
                                                       });
        const auto after = vk::buffer::make(device(), {
                                                          .size = 256 * sizeof(float),
                                                          .usage = vk::buffer_usage::transfer_dst,
                                                          .host = vk::host_access::read_write,
                                                          .name = "after",
                                                      });
        ASSERT_TRUE(first) << first.error();
        ASSERT_TRUE(second) << second.error();
        ASSERT_TRUE(third) << third.error();
        ASSERT_TRUE(before) << before.error();
        ASSERT_TRUE(after) << after.error();

        const auto shader = shaders::increment::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout = vk::set_layout::make(
            device(), {
                          .bindings =
                              {
                                  {.binding = 0, .type = vk::descriptor_type::storage_buffer},
                                  {.binding = 1, .type = vk::descriptor_type::storage_buffer},
                              },
                          .pushed = true,
                      });
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto chain = queue.record("chain");
        chain.copy(*third, *before);
        {
            auto pass = chain.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(0, {{0, *first}, {1, *second}});
            pass.dispatch(256 / 64);
            pass.push_descriptors(0, {{0, *second}, {1, *third}});
            pass.dispatch(256 / 64);
            pass.push_descriptors(0, {{0, *third}, {1, *first}});
            pass.dispatch(256 / 64);
        }
        chain.copy(*first, *after);

        const auto chained = queue.submit(std::move(chain));
        ASSERT_TRUE(chained) << chained.error();
        ASSERT_TRUE(device().wait(*chained));

        EXPECT_EQ(read<float>(*first), std::vector<float>(256, 4.0f));
        EXPECT_EQ(read<float>(*second), std::vector<float>(256, 2.0f));
        EXPECT_EQ(read<float>(*third), std::vector<float>(256, 3.0f));
        EXPECT_EQ(read<float>(*before), std::vector<float>(256, 0.0f));
        EXPECT_EQ(read<float>(*after), std::vector<float>(256, 4.0f));
        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "chain: copy third → before: barrier before: home → transfer_dst",
                      "chain: compute: barrier before: transfer_dst → home; memory: earlier work → compute",
                      "chain: compute: barrier memory: compute writes → compute",
                      "chain: compute: barrier memory: compute writes → compute",
                      "chain: copy first → after: barrier memory: compute writes → later work; after: home → "
                      "transfer_dst",
                      "chain: end: barrier after: transfer_dst → home",
                      "submit chain: ticket 1",
                  }));

        auto fan = queue.record("fan");
        {
            auto pass = fan.compute({.concurrent = true, .name = "out"});
            pass.bind(*pipeline);
            pass.push_descriptors(0, {{0, *first}, {1, *second}});
            pass.dispatch(256 / 64);
            pass.push_descriptors(0, {{0, *first}, {1, *third}});
            pass.dispatch(256 / 64);
        }

        const auto fanned = queue.submit(std::move(fan));
        ASSERT_TRUE(fanned) << fanned.error();
        ASSERT_TRUE(device().wait(*fanned));

        EXPECT_EQ(read<float>(*second), std::vector<float>(256, 5.0f));
        EXPECT_EQ(read<float>(*third), std::vector<float>(256, 5.0f));
        EXPECT_EQ(take_trace(), (std::vector<std::string>{
                                    "fan: compute out: barrier memory: earlier work → compute",
                                    "fan: end: barrier memory: compute writes → later work",
                                    "submit fan: ticket 2",
                                }));
    }

    TEST_F(vulkan, a_storage_image_is_filled_as_its_first_use_through_a_descriptor_set) {
        const auto queue = device().queue();

        auto canvas =
            vk::image::make(device(), {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 16, .height = 16},
                                          .usage = vk::image_usage::storage | vk::image_usage::transfer_src,
                                          .name = "canvas",
                                      });
        auto readback = vk::buffer::make(device(), {
                                                       .size = 16 * 16 * 4,
                                                       .usage = vk::buffer_usage::transfer_dst,
                                                       .host = vk::host_access::read_write,
                                                       .name = "readback",
                                                   });
        ASSERT_TRUE(canvas) << canvas.error();
        ASSERT_TRUE(readback) << readback.error();
        EXPECT_EQ(canvas->home(), vk::access::shader_write);

        const auto shader = shaders::fill::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout = vk::set_layout::make(
            device(), {.bindings = {{.binding = 0, .type = vk::descriptor_type::storage_image}}});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline =
            vk::compute_pipeline::make(device(), {
                                                     .shader = *shader,
                                                     .sets = {*layout},
                                                     .push_constant_size = 4 * sizeof(float),
                                                 });
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto target = vk::descriptor_set::make(device(), {.layout = *layout, .name = "target"});
        ASSERT_TRUE(target) << target.error();
        ASSERT_TRUE(target->write({{0, *canvas}}));

        constexpr auto magenta = std::array{1.0f, 0.0f, 1.0f, 1.0f};
        static_assert(pushes<vk::compute_pass, std::array<float, 4>> &&
                      !pushes<vk::compute_pass, std::span<const float>>);
        static_assert(pushes<vk::render_pass, std::array<float, 4>> &&
                      !pushes<vk::render_pass, std::span<const float>>);

        auto commands = queue.record("fill");
        {
            auto pass = commands.compute({.name = "magenta"});
            pass.bind(*pipeline);
            pass.bind(0, *target);
            pass.push_constants(std::as_bytes(std::span{magenta}));
            pass.dispatch(16 / 8, 16 / 8);
        }
        commands.copy(*canvas, *readback);

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        auto pixels = std::array<pixel, 16 * 16>{};
        ASSERT_TRUE(readback->read(std::as_writable_bytes(std::span{pixels})));
        EXPECT_TRUE(std::ranges::all_of(
            pixels, [](const pixel& value) -> bool { return value == pixel{255, 0, 255, 255}; }));

        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "descriptor pool 1: room for 64 sets",
                      "fill: compute magenta: barrier memory: earlier work → compute",
                      "fill: copy canvas → readback: barrier memory: compute writes → later work; canvas: "
                      "shader_write → transfer_src; readback: home → transfer_dst",
                      "fill: end: barrier canvas: transfer_src → shader_write; readback: transfer_dst → home",
                      "submit fill: first use: canvas undefined → shader_write; ticket 1",
                  }));
    }

    TEST_F(vulkan,
           a_dispatch_fails_at_submit_when_a_binding_its_pipeline_reads_refers_to_a_destroyed_buffer) {
        const auto queue = device().queue();
        const auto layout = vk::set_layout::make(
            device(), {
                          .bindings =
                              {
                                  {.binding = 0, .type = vk::descriptor_type::storage_buffer},
                                  {.binding = 1, .type = vk::descriptor_type::storage_buffer},
                              },
                      });
        ASSERT_TRUE(layout) << layout.error();

        const auto doubling_shader = shaders::doubling::compute();
        const auto incrementing_shader = shaders::increment::compute();
        ASSERT_TRUE(doubling_shader) << doubling_shader.error();
        ASSERT_TRUE(incrementing_shader) << incrementing_shader.error();
        const auto doubling =
            vk::compute_pipeline::make(device(), {.shader = *doubling_shader, .sets = {*layout}});
        const auto incrementing =
            vk::compute_pipeline::make(device(), {.shader = *incrementing_shader, .sets = {*layout}});
        ASSERT_TRUE(doubling) << doubling.error();
        ASSERT_TRUE(incrementing) << incrementing.error();

        const auto kept = storage(device(), "kept", 3.0f);
        ASSERT_TRUE(kept) << kept.error();
        auto doomed = storage(device(), "doomed", 0.0f);
        ASSERT_TRUE(doomed) << doomed.error();
        auto operands = vk::descriptor_set::make(device(), {.layout = *layout, .name = "operands"});
        ASSERT_TRUE(operands) << operands.error();
        ASSERT_TRUE(operands->write({{0, *kept}, {1, *doomed}}));

        const auto run = [&](const vk::compute_pipeline& pipeline) -> std::expected<void, rei::error> {
            auto commands = queue.record();
            {
                auto pass = commands.compute();
                pass.bind(pipeline);
                pass.bind(0, *operands);
                pass.dispatch(256 / 64);
            }

            return queue.submit(std::move(commands)).and_then([&](vk::ticket ticket) -> auto {
                return device().wait(ticket);
            });
        };

        ASSERT_TRUE(run(*incrementing));
        EXPECT_EQ(read<float>(*doomed), std::vector<float>(256, 4.0f));
        {
            const auto destroyed = std::move(*doomed);
        }

        ASSERT_TRUE(run(*doubling));
        EXPECT_EQ(read<float>(*kept), std::vector<float>(256, 6.0f));
        EXPECT_TRUE(
            has_error(run(*incrementing), vk::error_code::invalid_argument,
                      "dispatch in an unnamed compute pass: descriptor set 'operands' binding 1 refers "
                      "to buffer 'doomed', which was destroyed"));

        const auto replacement = storage(device(), "replacement", 0.0f);
        ASSERT_TRUE(replacement) << replacement.error();
        ASSERT_TRUE(operands->write({{1, *replacement}}));
        ASSERT_TRUE(run(*incrementing));
        EXPECT_EQ(read<float>(*replacement), std::vector<float>(256, 7.0f));
    }

    TEST_F(vulkan, a_shader_or_a_layout_that_does_not_fit_is_refused_and_the_binding_is_named) {
        EXPECT_TRUE(has_error(vk::shader::make({}), vk::error_code::invalid_spirv,
                              "the module is not valid SPIR-V: Invalid SPIR-V magic number."));
        EXPECT_EQ(vk::shader::make({}).error(), std::errc::bad_message);
        EXPECT_TRUE(has_error(vk::shader::make(std::array<std::uint32_t, 2>{0x07230203, 0x00010600}),
                              vk::error_code::invalid_spirv,
                              "the module is not valid SPIR-V: Invalid SPIR-V header."));
        EXPECT_TRUE(has_error(vk::shader::make(std::array<std::uint32_t, 5>{1, 2, 3, 4, 5}),
                              vk::error_code::invalid_spirv,
                              "the module is not valid SPIR-V: Invalid SPIR-V magic number."));
        EXPECT_TRUE(has_error(
            vk::shader::make(std::span{shaders::doubling::spirv}.first(shaders::doubling::spirv.size() - 3)),
            vk::error_code::invalid_spirv, "the module is not valid SPIR-V: End of input reached"));
        EXPECT_TRUE(has_error(vk::shader::make(spirv_that_crashed_the_reflector),
                              vk::error_code::invalid_spirv,
                              "the module is not valid SPIR-V: Invalid instruction OpCapability"));
        EXPECT_TRUE(has_error(vk::shader::make(shaders::doubling::spirv, "other"),
                              vk::error_code::invalid_argument,
                              "the module has no entry point 'other', it has main"));

        const auto doubling = shaders::doubling::compute();
        const auto incrementing = shaders::increment::compute();
        const auto filling = shaders::fill::compute();
        ASSERT_TRUE(doubling) << doubling.error();
        ASSERT_TRUE(incrementing) << incrementing.error();
        ASSERT_TRUE(filling) << filling.error();

        const auto uniform = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::uniform_buffer}},
                          .name = "uniform",
                      });
        const auto image = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::storage_image}},
                          .pushed = true,
                          .name = "image",
                      });
        const auto single =
            vk::set_layout::make(device(), {
                                               .bindings =
                                                   {
                                                       {
                                                           .binding = 0,
                                                           .type = vk::descriptor_type::storage_buffer,
                                                           .stages = vk::shader_stage::fragment,
                                                       },
                                                   },
                                               .name = "single",
                                           });
        const auto half = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::storage_buffer}},
                          .name = "half",
                      });
        ASSERT_TRUE(uniform) << uniform.error();
        ASSERT_TRUE(image) << image.error();
        ASSERT_TRUE(single) << single.error();
        ASSERT_TRUE(half) << half.error();

        EXPECT_TRUE(has_error(vk::compute_pipeline::make(device(), {.shader = *doubling, .name = "bare"}),
                              vk::error_code::layout_mismatch,
                              "compute pipeline 'bare': the compute shader uses set 0 binding 0 ('numbers'), "
                              "and the pipeline has 0 set layouts"));
        EXPECT_TRUE(has_error(vk::compute_pipeline::make(device(), {.shader = *doubling, .sets = {*uniform}}),
                              vk::error_code::layout_mismatch,
                              "set 0 binding 0 ('numbers') is a storage_buffer in the compute shader and a "
                              "uniform_buffer in set layout 'uniform'"));
        EXPECT_TRUE(has_error(
            vk::compute_pipeline::make(device(), {.shader = *doubling, .sets = {*single}}),
            vk::error_code::layout_mismatch,
            "set 0 binding 0 ('numbers') isn't visible to the compute stage in set layout 'single'"));
        EXPECT_TRUE(has_error(
            vk::compute_pipeline::make(device(), {.shader = *incrementing, .sets = {*half}}),
            vk::error_code::layout_mismatch,
            "the compute shader uses set 0 binding 1 ('target') as a storage_buffer, and set layout 'half' "
            "has no such binding"));
        EXPECT_TRUE(has_error(vk::compute_pipeline::make(device(), {.shader = *filling, .sets = {*image}}),
                              vk::error_code::layout_mismatch,
                              "the compute shader's push constants end at byte 16, and push_constant_size "
                              "is 0"));

        EXPECT_TRUE(
            has_error(vk::set_layout::make(device(),
                                           {
                                               .bindings =
                                                   {
                                                       {.binding = 2, .type = vk::descriptor_type::sampler},
                                                       {.binding = 2, .type = vk::descriptor_type::sampler},
                                                   },
                                               .name = "twice",
                                           }),
                      vk::error_code::invalid_argument, "set layout 'twice': binding 2 is listed twice"));
        EXPECT_TRUE(has_error(vk::descriptor_set::make(device(), {.layout = *image, .name = "loose"}),
                              vk::error_code::invalid_argument,
                              "descriptor set 'loose': set layout 'image' is pushed, so it has no sets"));
    }

    TEST_F(vulkan, misuse_of_a_compute_pass_and_of_descriptors_surfaces_with_names_and_nothing_is_submitted) {
        const auto queue = device().queue();
        const auto values = storage(device(), "values", 1.0f);
        ASSERT_TRUE(values) << values.error();

        auto misplaced =
            vk::image::make(device(), {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 16, .height = 16},
                                          .usage = vk::image_usage::storage | vk::image_usage::sampled,
                                          .home = vk::access::shader_read,
                                          .name = "misplaced",
                                      });
        const auto sampler = vk::sampler::make(device());
        ASSERT_TRUE(misplaced) << misplaced.error();
        ASSERT_TRUE(sampler) << sampler.error();

        const auto doubling_shader = shaders::doubling::compute();
        const auto filling_shader = shaders::fill::compute();
        ASSERT_TRUE(doubling_shader) << doubling_shader.error();
        ASSERT_TRUE(filling_shader) << filling_shader.error();

        const auto allocated = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::storage_buffer}},
                          .name = "allocated",
                      });
        const auto pushed = vk::set_layout::make(
            device(), {
                          .bindings = {{.binding = 0, .type = vk::descriptor_type::storage_image}},
                          .pushed = true,
                          .name = "pushed",
                      });
        ASSERT_TRUE(allocated) << allocated.error();
        ASSERT_TRUE(pushed) << pushed.error();

        const auto doubling = vk::compute_pipeline::make(
            device(), {.shader = *doubling_shader, .sets = {*allocated}, .name = "doubling"});
        const auto filling = vk::compute_pipeline::make(device(), {
                                                                      .shader = *filling_shader,
                                                                      .sets = {*pushed},
                                                                      .push_constant_size = 4 * sizeof(float),
                                                                      .name = "filling",
                                                                  });
        ASSERT_TRUE(doubling) << doubling.error();
        ASSERT_TRUE(filling) << filling.error();

        auto operands = vk::descriptor_set::make(device(), {.layout = *allocated, .name = "operands"});
        ASSERT_TRUE(operands) << operands.error();
        EXPECT_TRUE(has_error(
            operands->write({{0, *sampler}}), vk::error_code::invalid_argument,
            "write into descriptor set 'operands': binding 0 is a storage_buffer and was given a sampler"));
        EXPECT_TRUE(
            has_error(operands->write({{4, *values}}), vk::error_code::invalid_argument,
                      "write into descriptor set 'operands': binding 4 isn't in set layout 'allocated'"));

        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute({.name = "empty"});
                pass.dispatch(1);
            },
            "dispatch in compute pass 'empty': no pipeline is bound"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*doubling);
                pass.dispatch(1);
            },
            "compute pipeline 'doubling' reads set 0, and nothing is bound or pushed there"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*doubling);
                pass.push_descriptors(0, {{0, *values}});
            },
            "push_descriptors in an unnamed compute pass: set 0 of compute pipeline 'doubling' has a layout "
            "that isn't pushed"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*filling);
                pass.bind(0, *operands);
            },
            "bind of descriptor set 'operands' in an unnamed compute pass: it was made with set layout "
            "'allocated', and set 0 of compute pipeline 'filling' has set layout 'pushed'"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*filling);
                pass.push_descriptors(0, {{0, *misplaced}});
            },
            "binding 0 is a storage_image, and the home of image 'misplaced' is shader_read"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*filling);
                pass.push_constants(1.0f);
            },
            "push_constants in an unnamed compute pass: 4 bytes given, and the push_constant_size of compute "
            "pipeline 'filling' is 16"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute({.name = "open"});
                commands.copy(*values, *values);
            },
            "copy from a buffer: compute pass 'open' is still open"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.end();
                pass.dispatch(1);
            },
            "dispatch in a compute pass that has ended"));

        auto unfinished = queue.record("unfinished");
        auto pass = unfinished.compute({.name = "open"});
        EXPECT_TRUE(has_error(queue.submit(std::move(unfinished)), vk::error_code::invalid_argument,
                              "submit of unfinished: compute pass 'open' is still open"));
        pass.bind(*doubling);
        pass.bind(0, *operands);
        pass.push_constants(1.0f);
        pass.dispatch(1);
        pass.dispatch_indirect(*values);

        ASSERT_TRUE(device().wait_idle());
        EXPECT_EQ(read<float>(*values), std::vector<float>(256, 1.0f));
    }

    TEST_F(vulkan, calls_on_submitted_commands_and_on_a_moved_buffer_do_nothing_and_are_reported) {
        const auto queue = device().queue();
        auto values = storage(device(), "values", 1.0f);
        ASSERT_TRUE(values) << values.error();
        auto bytes = std::vector<std::byte>(4);

        auto commands = queue.record("once");
        ASSERT_TRUE(queue.submit(std::move(commands)));
        commands.upload(*values, bytes);
        commands.copy(*values, *values);
        commands.barrier(
            {{.target = *values, .from = vk::access::shader_write, .to = vk::access::shader_read}});
        commands.compute().dispatch(1);
        commands.render({}).draw({.vertices = 3});
        EXPECT_EQ(commands.handle(), VkCommandBuffer{});
        EXPECT_TRUE(has_error(queue.submit(std::move(commands)), vk::error_code::invalid_argument,
                              "submit of commands that were already submitted or moved from"));

        const auto taken = std::move(*values);
        EXPECT_TRUE(has_error(values->write(bytes), vk::error_code::invalid_argument,
                              "write into a buffer: the buffer was moved from"));
        EXPECT_TRUE(has_error(values->read(bytes), vk::error_code::invalid_argument,
                              "read from a buffer: the buffer was moved from"));
        EXPECT_TRUE(has_error(values->flush(), vk::error_code::invalid_argument,
                              "flush of a buffer: the buffer was moved from"));
        ASSERT_TRUE(device().wait_idle());
    }

    TEST_F(vulkan, push_constants_outlive_a_bind_of_their_size_and_a_dispatch_without_them_is_refused) {
        const auto queue = device().queue();
        const auto canvas = vk::image::make(device(), {
                                                          .format = vk::format::r8g8b8a8_unorm,
                                                          .extent = {.width = 8, .height = 8},
                                                          .usage = vk::image_usage::storage,
                                                          .name = "canvas",
                                                      });
        ASSERT_TRUE(canvas) << canvas.error();
        const auto shader = shaders::fill::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::fill::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();

        const auto filling = [&](std::uint32_t size,
                                 std::string name) -> std::expected<vk::compute_pipeline, rei::error> {
            return vk::compute_pipeline::make(device(), {
                                                            .shader = *shader,
                                                            .sets = {*layout},
                                                            .push_constant_size = size,
                                                            .name = std::move(name),
                                                        });
        };
        const auto first = filling(4 * sizeof(float), "first");
        const auto second = filling(4 * sizeof(float), "second");
        const auto wide = filling(8 * sizeof(float), "wide");
        ASSERT_TRUE(first) << first.error();
        ASSERT_TRUE(second) << second.error();
        ASSERT_TRUE(wide) << wide.error();

        const auto dispatch = [&](vk::compute_pass& pass, const vk::compute_pipeline& pipeline) -> void {
            pass.bind(pipeline);
            pass.push_descriptors(shaders::fill::set_0{.target = *canvas});
            pass.dispatch(1);
        };
        constexpr auto refusal =
            std::string_view{"dispatch in an unnamed compute pass: compute pipeline 'second' reads push "
                             "constants, and its 16 bytes aren't pushed"};
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                dispatch(pass, *second);
            },
            refusal));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                auto pass = commands.compute();
                pass.bind(*wide);
                pass.push_constants(std::array<float, 8>{});
                dispatch(pass, *second);
            },
            refusal));

        auto commands = queue.record();
        {
            auto pass = commands.compute();
            pass.bind(*first);
            pass.push_constants(std::array<float, 4>{});
            dispatch(pass, *second);
        }
        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));
    }

    TEST_F(vulkan, a_compute_pipeline_runs_at_a_pinned_subgroup_size_and_refuses_one_the_device_lacks) {
        const auto queue = device().queue();
        const auto lanes = vk::buffer::make(device(), {
                                                          .size = 64 * sizeof(std::uint32_t),
                                                          .usage = vk::buffer_usage::storage_buffer,
                                                          .host = vk::host_access::read_write,
                                                          .name = "lanes",
                                                      });
        ASSERT_TRUE(lanes) << lanes.error();
        const auto shader = shaders::pinned::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::pinned::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();

        const auto pinned = [&](std::uint32_t size) -> std::expected<vk::compute_pipeline, rei::error> {
            return vk::compute_pipeline::make(device(), {
                                                            .shader = *shader,
                                                            .subgroup_size = size,
                                                            .sets = {*layout},
                                                            .name = "pinned",
                                                        });
        };
        const auto refused = [&](std::uint32_t size, std::string_view takes) -> testing::AssertionResult {
            const auto sizes = device().subgroups();
            return has_error(
                pinned(size), vk::error_code::invalid_argument,
                std::format("compute pipeline 'pinned': subgroup_size is {}, and '{}' {} from {} to {}", size,
                            device().physical().name, takes, sizes.min, sizes.max));
        };

        const auto sizes = device().subgroups();
        if (!sizes.selectable && sizes.min != sizes.max) {
            EXPECT_TRUE(refused(sizes.min, "picks one itself,"));
            GTEST_SKIP() << "the device picks the subgroup size of each pipeline itself";
        }

        for (auto size = sizes.min; size <= sizes.max; size *= 2) {
            const auto pipeline = pinned(size);
            ASSERT_TRUE(pipeline) << pipeline.error();

            auto commands = queue.record();
            {
                auto pass = commands.compute();
                pass.bind(*pipeline);
                pass.push_descriptors(shaders::pinned::set_0{.lanes = *lanes});
                pass.dispatch(1);
            }
            const auto ticket = queue.submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            ASSERT_TRUE(device().wait(*ticket));

            EXPECT_EQ(read<std::uint32_t>(*lanes), std::vector<std::uint32_t>(64, size));
        }

        EXPECT_TRUE(refused(sizes.min / 2, "takes a power of two"));
        EXPECT_TRUE(refused(sizes.min + 1, "takes a power of two"));
        EXPECT_TRUE(refused(sizes.max * 2, "takes a power of two"));
    }

    TEST_F(vulkan, a_specialization_constant_reaches_the_shader_and_an_unknown_id_is_refused) {
        const auto queue = device().queue();
        auto results = vk::buffer::make(device(), {
                                                      .size = 8 * sizeof(float),
                                                      .usage = vk::buffer_usage::storage_buffer,
                                                      .host = vk::host_access::read_write,
                                                      .name = "results",
                                                  });
        ASSERT_TRUE(results) << results.error();
        const auto shader = shaders::specialized::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout = vk::set_layout::make(
            device(), {.bindings = shaders::specialized::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();

        const auto specialized = [&](std::vector<vk::specialization> constants)
            -> std::expected<vk::compute_pipeline, rei::error> {
            return vk::compute_pipeline::make(device(), {
                                                            .shader = *shader,
                                                            .specialize = std::move(constants),
                                                            .sets = {*layout},
                                                            .name = "specialized",
                                                        });
        };

        const auto by_default = std::vector<float>{-4.5f, -3.0f, -1.5f, 0.0f, 9.0f, 9.0f, 9.0f, 9.0f};
        const auto chosen = shaders::specialized::specializations{
            .width = 8,
            .shift = 2,
            .factor = 0.5f,
            .negated = true,
        };
        const auto runs = std::vector<std::pair<std::vector<vk::specialization>, std::vector<float>>>{
            {std::vector<vk::specialization>{}, by_default},
            {shaders::specialized::specializations{}.values(), by_default},
            {chosen.values(), {-1.0f, -1.5f, -2.0f, -2.5f, -3.0f, -3.5f, -4.0f, -4.5f}},
        };
        for (const auto& [constants, expected] : runs) {
            const auto untouched = std::vector<float>(8, 9.0f);
            ASSERT_TRUE(results->write(std::as_bytes(std::span{untouched})));
            const auto pipeline = specialized(constants);
            ASSERT_TRUE(pipeline) << pipeline.error();

            auto commands = queue.record();
            {
                auto pass = commands.compute();
                pass.bind(*pipeline);
                pass.push_descriptors(shaders::specialized::set_0{.results = *results});
                pass.dispatch(1);
            }
            const auto ticket = queue.submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            ASSERT_TRUE(device().wait(*ticket));

            EXPECT_EQ(read<float>(*results), expected);
        }

        EXPECT_EQ(shader->local_size().width, 4U);
        EXPECT_EQ(shaders::specialized::local_size.width, 4U);
        EXPECT_TRUE(has_error(specialized({vk::specialization{3U, 1U}}), vk::error_code::layout_mismatch,
                              "compute pipeline 'specialized': the shader has no specialization constant 3"));
        EXPECT_TRUE(has_error(specialized({vk::specialization{0U, 4U}, vk::specialization{0U, 8U}}),
                              vk::error_code::invalid_argument,
                              "compute pipeline 'specialized': specialization constant 0 is given twice"));
    }
} // namespace rei::gpu::tests
