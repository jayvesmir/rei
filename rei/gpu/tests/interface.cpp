#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/tests/shaders/divide.hpp"
#include "rei/gpu/tests/shaders/fill.hpp"
#include "rei/gpu/tests/shaders/fill_numbers.hpp"
#include "rei/gpu/tests/shaders/fill_pairs.hpp"
#include "rei/gpu/tests/shaders/gather.hpp"
#include "rei/gpu/tests/shaders/post.hpp"
#include "rei/gpu/tests/shaders/scale.hpp"
#include "rei/gpu/tests/shaders/shift.hpp"
#include "rei/gpu/tests/shaders/surface.hpp"
#include "rei/gpu/tests/shaders/walk_links.hpp"
#include "rei/gpu/tests/support.hpp"

namespace rei::gpu::tests {
    namespace {
        struct corner {
            std::array<float, 2> position;
        };

        struct placement {
            std::array<float, 2> offset;
            std::array<float, 4> shade;
        };

        template <std::uint32_t first_location, typename... MemberTypes>
        concept surface_input =
            requires(MemberTypes... members) { shaders::surface::vertex_input<first_location>(members...); };

        static_assert(surface_input<0, decltype(&corner::position)>);
        static_assert(surface_input<1, decltype(&placement::offset), decltype(&placement::shade)>);
        static_assert(!surface_input<1, decltype(&placement::shade), decltype(&placement::offset)>);
        static_assert(!surface_input<2, decltype(&placement::offset), decltype(&placement::shade)>);

        static_assert(vk::descriptor_block<shaders::surface::set_0>);
        static_assert(!vk::descriptor_block<shaders::surface::constants>);
        static_assert(sizeof(shaders::surface::constants) == 80);
        static_assert(sizeof(shaders::post::constants) == 16);

        static_assert(std::is_same_v<decltype(shaders::fill_numbers::constants::target), std::uint64_t>);
        static_assert(offsetof(shaders::fill_numbers::constants, factor) == 8);
        static_assert(std::is_same_v<decltype(shaders::fill_pairs::constants::target), std::uint64_t>);
        static_assert(offsetof(shaders::fill_pairs::constants, factor) == 8);
        static_assert(std::is_same_v<decltype(shaders::walk_links::constants::first), std::uint64_t>);
        static_assert(offsetof(shaders::walk_links::constants, count) == 8);

        static_assert(std::to_underlying(shaders::divide::variant::whole) == 0);
        static_assert(std::to_underlying(shaders::divide::variant::exact) == 1);
    } // namespace

    TEST(vulkan_interfaces, generated_headers_describe_what_glsl_and_slang_shaders_declare) {
        EXPECT_EQ(shaders::post::set_0::bindings(),
                  (std::vector<vk::set_binding>{
                      {
                          .binding = 0,
                          .type = vk::descriptor_type::combined_image_sampler,
                          .stages = vk::shader_stage::fragment,
                      },
                  }));
        EXPECT_EQ(shaders::fill::local_size.width, 8U);
        EXPECT_EQ(shaders::fill::local_size.height, 8U);

        EXPECT_EQ(shaders::surface::set_0::bindings(), (std::vector<vk::set_binding>{
                                                           {
                                                               .binding = 0,
                                                               .type = vk::descriptor_type::uniform_buffer,
                                                               .stages = vk::shader_stage::fragment,
                                                           },
                                                           {
                                                               .binding = 1,
                                                               .type = vk::descriptor_type::sampled_image,
                                                               .stages = vk::shader_stage::fragment,
                                                           },
                                                           {
                                                               .binding = 2,
                                                               .type = vk::descriptor_type::sampler,
                                                               .stages = vk::shader_stage::fragment,
                                                           },
                                                       }));
        EXPECT_EQ(shaders::shift::set_0::bindings(), (std::vector<vk::set_binding>{
                                                         {
                                                             .binding = 1,
                                                             .type = vk::descriptor_type::storage_buffer,
                                                             .stages = vk::shader_stage::compute,
                                                         },
                                                     }));
        EXPECT_EQ(shaders::scale::local_size.width, 64U);
        EXPECT_EQ(shaders::shift::local_size.width, 32U);

        const auto scaling = shaders::scale::compute();
        const auto fragment = shaders::surface::fragment();
        ASSERT_TRUE(scaling) << scaling.error();
        ASSERT_TRUE(fragment) << fragment.error();
        EXPECT_EQ(scaling->entry_point(), "scale");
        EXPECT_EQ(scaling->local_size().width, 64U);
        EXPECT_EQ(fragment->stage(), vk::shader_stage::fragment);
    }

    TEST_F(vulkan, a_slang_pipeline_draws_through_its_generated_interface) {
        const auto queue = device().queue();
        const auto target = vk::image::make(
            device(), {
                          .format = vk::format::r8g8b8a8_unorm,
                          .extent = {.width = 4, .height = 4},
                          .usage = vk::image_usage::color_attachment | vk::image_usage::transfer_src,
                          .name = "target",
                      });
        const auto texture =
            vk::image::make(device(), {
                                          .format = vk::format::r8g8b8a8_unorm,
                                          .extent = {.width = 1, .height = 1},
                                          .usage = vk::image_usage::sampled | vk::image_usage::transfer_dst,
                                          .name = "texture",
                                      });
        const auto sampler = vk::sampler::make(device());
        const auto readback = vk::buffer::make(device(), {
                                                             .size = 4 * 4 * sizeof(pixel),
                                                             .usage = vk::buffer_usage::transfer_dst,
                                                             .host = vk::host_access::read_write,
                                                             .name = "readback",
                                                         });
        auto colors = vk::buffer::make(device(), {
                                                     .size = 4 * sizeof(float),
                                                     .usage = vk::buffer_usage::uniform_buffer,
                                                     .host = vk::host_access::write,
                                                     .name = "colors",
                                                 });
        auto corners = vk::buffer::make(device(), {
                                                      .size = 6 * sizeof(corner),
                                                      .usage = vk::buffer_usage::vertex_buffer,
                                                      .host = vk::host_access::write,
                                                      .name = "corners",
                                                  });
        auto instances = vk::buffer::make(device(), {
                                                        .size = 2 * sizeof(placement),
                                                        .usage = vk::buffer_usage::vertex_buffer,
                                                        .host = vk::host_access::write,
                                                        .name = "instances",
                                                    });
        ASSERT_TRUE(target) << target.error();
        ASSERT_TRUE(texture) << texture.error();
        ASSERT_TRUE(sampler) << sampler.error();
        ASSERT_TRUE(readback) << readback.error();
        ASSERT_TRUE(colors) << colors.error();
        ASSERT_TRUE(corners) << corners.error();
        ASSERT_TRUE(instances) << instances.error();

        const auto white = std::array{1.0f, 1.0f, 1.0f, 1.0f};
        const auto square = std::array{
            corner{{-1.0f, -1.0f}}, corner{{1.0f, -1.0f}}, corner{{1.0f, 1.0f}},
            corner{{-1.0f, -1.0f}}, corner{{1.0f, 1.0f}},  corner{{-1.0f, 1.0f}},
        };
        const auto halves = std::array{
            placement{.offset = {0.0f, 0.0f}, .shade = {1.0f, 0.0f, 0.0f, 1.0f}},
            placement{.offset = {2.0f, 0.0f}, .shade = {0.0f, 1.0f, 0.0f, 1.0f}},
        };
        ASSERT_TRUE(colors->write(std::as_bytes(std::span{white})));
        ASSERT_TRUE(corners->write(std::as_bytes(std::span{square})));
        ASSERT_TRUE(instances->write(std::as_bytes(std::span{halves})));

        const auto layout = vk::set_layout::make(device(), {.bindings = shaders::surface::set_0::bindings()});
        ASSERT_TRUE(layout) << layout.error();
        auto material = vk::descriptor_set::make(device(), {.layout = *layout, .name = "material"});
        ASSERT_TRUE(material) << material.error();
        ASSERT_TRUE(material->write(shaders::surface::set_0{
            .material = *colors,
            .albedo = *texture,
            .nearest = *sampler,
        }));

        const auto vertex_shader = shaders::surface::vertex();
        const auto fragment_shader = shaders::surface::fragment();
        ASSERT_TRUE(vertex_shader) << vertex_shader.error();
        ASSERT_TRUE(fragment_shader) << fragment_shader.error();

        auto per_instance = shaders::surface::vertex_input<1>(&placement::offset, &placement::shade);
        per_instance.per_instance = true;
        const auto pipeline = vk::graphics_pipeline::make(
            device(), {
                          .vertex = *vertex_shader,
                          .fragment = *fragment_shader,
                          .vertex_input = {shaders::surface::vertex_input(&corner::position), per_instance},
                          .color = {{.format = target->format()}},
                          .sets = {*layout},
                          .push_constant_size = sizeof(shaders::surface::constants),
                          .name = "surface",
                      });
        ASSERT_TRUE(pipeline) << pipeline.error();

        const auto left_half = std::array{
            0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -0.5f, 0.0f, 0.0f, 1.0f,
        };
        const auto yellow = std::array{pixel{255, 255, 0, 255}};
        auto commands = queue.record("surface");
        commands.upload(*texture, std::as_bytes(std::span{yellow}));
        {
            auto pass = commands.render({.color = {{.target = *target}}});
            pass.bind(*pipeline);
            pass.bind(shaders::surface::set_0::set, *material);
            pass.push_constants(shaders::surface::constants{
                .projection = left_half,
                .tint = {0.0f, 0.0f, 1.0f, 1.0f},
            });
            pass.bind_vertex_buffer(0, *corners);
            pass.bind_vertex_buffer(1, *instances);
            pass.draw({.vertices = 6, .instances = 2});
        }
        commands.copy(*target, *readback);

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        const auto drawn = read<pixel>(*readback);
        EXPECT_EQ(drawn[(1 * 4) + 0], (pixel{255, 0, 255, 255}));
        EXPECT_EQ(drawn[(2 * 4) + 1], (pixel{255, 0, 255, 255}));
        EXPECT_EQ(drawn[(1 * 4) + 2], (pixel{0, 255, 255, 255}));
        EXPECT_EQ(drawn[(2 * 4) + 3], (pixel{0, 255, 255, 255}));
    }

    TEST_F(vulkan, slang_kernels_of_one_module_compute_through_their_generated_interfaces) {
        const auto queue = device().queue();
        auto source = vk::buffer::make(device(), {
                                                     .size = 256 * sizeof(float),
                                                     .usage = vk::buffer_usage::storage_buffer,
                                                     .host = vk::host_access::write,
                                                     .name = "source",
                                                 });
        const auto target = vk::buffer::make(device(), {
                                                           .size = 256 * sizeof(float),
                                                           .usage = vk::buffer_usage::storage_buffer,
                                                           .host = vk::host_access::read_write,
                                                           .name = "target",
                                                       });
        ASSERT_TRUE(source) << source.error();
        ASSERT_TRUE(target) << target.error();

        const auto twos = std::vector<float>(256, 2.0f);
        ASSERT_TRUE(source->write(std::as_bytes(std::span{twos})));

        const auto scaling_shader = shaders::scale::compute();
        const auto shifting_shader = shaders::shift::compute();
        const auto scaled = vk::set_layout::make(device(), {
                                                               .bindings = shaders::scale::set_0::bindings(),
                                                               .pushed = true,
                                                           });
        const auto shifted = vk::set_layout::make(device(), {
                                                                .bindings = shaders::shift::set_0::bindings(),
                                                                .pushed = true,
                                                            });
        ASSERT_TRUE(scaling_shader) << scaling_shader.error();
        ASSERT_TRUE(shifting_shader) << shifting_shader.error();
        ASSERT_TRUE(scaled) << scaled.error();
        ASSERT_TRUE(shifted) << shifted.error();

        const auto scaling =
            vk::compute_pipeline::make(device(), {
                                                     .shader = *scaling_shader,
                                                     .sets = {*scaled},
                                                     .push_constant_size = sizeof(shaders::scale::constants),
                                                     .name = "scaling",
                                                 });
        const auto shifting =
            vk::compute_pipeline::make(device(), {
                                                     .shader = *shifting_shader,
                                                     .sets = {*shifted},
                                                     .push_constant_size = sizeof(shaders::shift::constants),
                                                     .name = "shifting",
                                                 });
        ASSERT_TRUE(scaling) << scaling.error();
        ASSERT_TRUE(shifting) << shifting.error();

        auto commands = queue.record("kernels");
        {
            auto pass = commands.compute();
            pass.bind(*scaling);
            pass.push_descriptors(shaders::scale::set_0{.source = *source, .target = *target});
            pass.push_constants(shaders::scale::constants{.factor = 3.0f});
            pass.dispatch(256 / shaders::scale::local_size.width);

            pass.bind(*shifting);
            pass.push_descriptors(shaders::shift::set_0{.target = *target});
            pass.push_constants(shaders::shift::constants{.amount = 1.0f});
            pass.dispatch(256 / shaders::shift::local_size.width);
        }

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        EXPECT_EQ(read<float>(*target), std::vector<float>(256, 7.0f));
        EXPECT_EQ(take_trace(), (std::vector<std::string>{
                                    "kernels: compute: barrier memory: earlier work → compute",
                                    "kernels: compute: barrier memory: compute writes → compute",
                                    "kernels: end: barrier memory: compute writes → later work",
                                    "submit kernels: ticket 1",
                                }));
    }

    TEST_F(vulkan, a_uniform_block_and_a_storage_buffer_are_read_as_their_mirrors_wrote_them) {
        const auto queue = device().queue();
        auto scene = vk::buffer::make(device(), {
                                                    .size = sizeof(shaders::gather::scene_data),
                                                    .usage = vk::buffer_usage::uniform_buffer,
                                                    .host = vk::host_access::write,
                                                    .name = "scene",
                                                });
        const auto results = vk::buffer::make(device(), {
                                                            .size = 9 * sizeof(float),
                                                            .usage = vk::buffer_usage::storage_buffer,
                                                            .host = vk::host_access::read_write,
                                                            .name = "results",
                                                        });
        auto particles = vk::buffer::make(device(), {
                                                        .size = 3 * sizeof(shaders::gather::particle),
                                                        .usage = vk::buffer_usage::storage_buffer,
                                                        .host = vk::host_access::write,
                                                        .name = "particles",
                                                    });
        ASSERT_TRUE(scene) << scene.error();
        ASSERT_TRUE(results) << results.error();
        ASSERT_TRUE(particles) << particles.error();

        auto turn = std::array<float, 16>{};
        turn[(3 * 4) + 2] = 5.5f;
        const auto written = shaders::gather::scene_data{
            .lights = {{
                {.value = {.direction = {0.25f, 0.0f, 0.0f}, .intensity = 1.0f, .color = {1.0f, 1.0f, 1.0f}}},
                {.value = {.direction = {0.0f, 1.0f, 0.0f}, .intensity = 2.5f, .color = {0.0f, 0.0f, 0.75f}}},
            }},
            .weights = {{{.value = 0.5f}, {.value = 1.5f}, {.value = 3.5f}}},
            .tint = {0.0f, 4.5f, 0.0f},
            .count = 7,
            .turns = {{{}, turn}},
        };
        ASSERT_TRUE(scene->write(std::as_bytes(std::span{&written, 1})));
        ASSERT_TRUE(particles->write(std::array{
            shaders::gather::particle{.place = {}, .mass = 1.0f, .speed = {1.0f, 1.0f, 1.0f}},
            shaders::gather::particle{.place = {}, .mass = 6.5f, .speed = {2.0f, 2.0f, 2.0f}},
            shaders::gather::particle{.place = {}, .mass = 3.0f, .speed = {3.0f, 3.0f, 8.5f}},
        }));

        const auto shader = shaders::gather::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::gather::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();

        auto commands = queue.record("gather");
        {
            auto pass = commands.compute();
            pass.bind(*pipeline);
            pass.push_descriptors(shaders::gather::set_0{
                .scene = *scene,
                .results = *results,
                .particles = *particles,
            });
            pass.dispatch(1);
        }

        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        EXPECT_EQ(read<float>(*results),
                  (std::vector<float>{0.25f, 2.5f, 0.75f, 3.5f, 4.5f, 7.0f, 5.5f, 6.5f, 8.5f}));
    }

    TEST_F(vulkan, variants_of_one_source_share_an_interface_and_compute_differently) {
        const auto queue = device().queue();
        auto source = vk::buffer::make(device(), {
                                                     .size = 2 * sizeof(std::uint32_t),
                                                     .usage = vk::buffer_usage::storage_buffer,
                                                     .host = vk::host_access::write,
                                                     .name = "source",
                                                 });
        const auto target = vk::buffer::make(device(), {
                                                           .size = 2 * sizeof(float),
                                                           .usage = vk::buffer_usage::storage_buffer,
                                                           .host = vk::host_access::read_write,
                                                           .name = "target",
                                                       });
        ASSERT_TRUE(source) << source.error();
        ASSERT_TRUE(target) << target.error();
        const auto dividends = std::array{7U, 9U};
        ASSERT_TRUE(source->write(std::as_bytes(std::span{dividends})));

        const auto layout =
            vk::set_layout::make(device(), {.bindings = shaders::divide::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();

        const auto expected = std::array{
            std::pair{shaders::divide::variant::whole, std::vector<float>{3.0f, 4.0f}},
            std::pair{shaders::divide::variant::exact, std::vector<float>{3.5f, 4.5f}},
        };
        for (const auto& [variant, quotients] : expected) {
            const auto shader = shaders::divide::compute(variant);
            ASSERT_TRUE(shader) << shader.error();
            const auto pipeline = vk::compute_pipeline::make(
                device(), {
                              .shader = *shader,
                              .sets = {*layout},
                              .push_constant_size = sizeof(shaders::divide::constants),
                          });
            ASSERT_TRUE(pipeline) << pipeline.error();

            auto commands = queue.record();
            {
                auto pass = commands.compute();
                pass.bind(*pipeline);
                pass.push_descriptors(shaders::divide::set_0{.source = *source, .target = *target});
                pass.push_constants(shaders::divide::constants{.divisor = 2});
                pass.dispatch(2);
            }

            const auto ticket = queue.submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            ASSERT_TRUE(device().wait(*ticket));

            EXPECT_EQ(read<float>(*target), quotients);
        }

        EXPECT_TRUE(has_error(shaders::divide::compute(std::bit_cast<shaders::divide::variant>(2U)),
                              vk::error_code::invalid_argument, "shaders::divide has no variant 2"));
    }

    TEST_F(vulkan, a_kernel_writes_through_a_pointer_in_its_push_constants) {
        const auto made = vk::device::make(instance(), {.require = {vk::feature::buffer_device_address}});
        ASSERT_TRUE(made) << made.error();
        auto memory = vk::buffer::make(
            *made, {
                       .size = 12 * sizeof(float),
                       .usage = vk::buffer_usage::storage_buffer | vk::buffer_usage::shader_device_address,
                       .host = vk::host_access::read_write,
                       .name = "memory",
                   });
        ASSERT_TRUE(memory) << memory.error();
        const auto address = memory->address();
        ASSERT_TRUE(address);

        const auto numbers = shaders::fill_numbers::compute();
        const auto pairs = shaders::fill_pairs::compute();
        const auto links = shaders::walk_links::compute();
        ASSERT_TRUE(numbers) << numbers.error();
        ASSERT_TRUE(pairs) << pairs.error();
        ASSERT_TRUE(links) << links.error();

        const auto run =
            [&]<typename ConstantsType>(const vk::shader& shader,
                                        const ConstantsType& constants) -> std::expected<void, rei::error> {
            const auto pipeline = vk::compute_pipeline::make(
                *made, {.shader = shader, .push_constant_size = sizeof(ConstantsType)});
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto queue = made->queue();
            auto commands = queue.record();
            {
                auto pass = commands.compute();
                pass.bind(*pipeline);
                pass.push_constants(constants);
                pass.dispatch(1);
            }

            return queue.submit(std::move(commands)).and_then([&](vk::ticket ticket) -> auto {
                return made->wait(ticket);
            });
        };

        const auto zeros = std::vector<float>(12);
        ASSERT_TRUE(memory->write(std::as_bytes(std::span{zeros})));
        const auto numbered =
            run(*numbers, shaders::fill_numbers::constants{.target = *address, .factor = 0.5f});
        ASSERT_TRUE(numbered) << numbered.error();
        const auto paired = run(*pairs, shaders::fill_pairs::constants{
                                            .target = *address + (4 * sizeof(float)),
                                            .factor = 2.0f,
                                        });
        ASSERT_TRUE(paired) << paired.error();
        EXPECT_EQ(read<float>(*memory), (std::vector<float>{0.0f, 0.5f, 1.0f, 1.5f, 0.0f, 0.0f, 0.0f, 2.0f,
                                                            0.0f, 4.0f, 0.0f, 6.0f}));

        struct link {
            std::uint64_t next;
            float value;
        };

        const auto chain = std::array{
            link{.next = *address + (2 * sizeof(link)), .value = 0.0f},
            link{.next = *address, .value = 0.0f},
            link{.next = *address + sizeof(link), .value = 0.0f},
        };
        ASSERT_TRUE(memory->write(std::as_bytes(std::span{chain})));
        const auto walked = run(*links, shaders::walk_links::constants{.first = *address, .count = 3});
        ASSERT_TRUE(walked) << walked.error();
        const auto visited = read<link>(*memory);
        EXPECT_EQ(visited[0].value, 1.0f);
        EXPECT_EQ(visited[2].value, 2.0f);
        EXPECT_EQ(visited[1].value, 3.0f);
    }
} // namespace rei::gpu::tests
