#include <algorithm>
#include <array>
#include <expected>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/media/backend/picture.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/vk/copy_shaders.hpp"
#include "rei/media/vk/picture_shaders.hpp"
#include "rei/media/vk/wide_copy_shaders.hpp"
#include "rei/media/vk/wide_picture_shaders.hpp"

namespace rei::media::vk::detail {
    namespace {
        constexpr auto wide_sources = std::to_array({
            gpu::vk::format::a2b10g10r10_unorm_pack32,
            gpu::vk::format::a2r10g10b10_unorm_pack32,
            gpu::vk::format::r16g16b16a16_unorm,
            gpu::vk::format::r16g16b16a16_sfloat,
            gpu::vk::format::r32g32b32a32_sfloat,
            gpu::vk::format::b10g11r11_ufloat_pack32,
            gpu::vk::format::e5b9g9r9_ufloat_pack32,
        });
    } // namespace

    auto input_picture::make(gpu::vk::image image, std::string_view name)
        -> std::expected<input_picture, rei::error> {
        const auto wide = image.format() != gpu::vk::format::g8_b8r8_2plane_420_unorm;
        auto luma = gpu::vk::image_view::make(
            image, {
                       .plane = 0,
                       .format = wide ? std::optional{gpu::vk::format::r16_uint} : std::nullopt,
                       .name = std::format("{} luma", name),
                   });
        if (!luma) {
            return std::unexpected(std::move(luma).error());
        }
        auto chroma = gpu::vk::image_view::make(
            image, {
                       .plane = 1,
                       .format = wide ? std::optional{gpu::vk::format::r16g16_uint} : std::nullopt,
                       .name = std::format("{} chroma", name),
                   });
        if (!chroma) {
            return std::unexpected(std::move(chroma).error());
        }

        return input_picture{
            .image = std::move(image),
            .luma = *std::move(luma),
            .chroma = *std::move(chroma),
        };
    }

    picture_pass::picture_pass(gpu::vk::set_layout layout, gpu::vk::compute_pipeline pipeline,
                               gpu::vk::set_layout copy_layout, gpu::vk::compute_pipeline copy,
                               media::frame_format format, media::matrix matrix,
                               media::chroma_siting siting) noexcept
        : m_layout(std::move(layout)), m_pipeline(std::move(pipeline)), m_copy_layout(std::move(copy_layout)),
          m_copy(std::move(copy)), m_format(format), m_matrix(matrix), m_siting(siting) {}

    auto picture_pass::make(const gpu::vk::device& device, media::frame_format format, media::matrix matrix,
                            media::chroma_siting siting) -> std::expected<picture_pass, rei::error> {
        namespace shaders = detail::picture_shaders;
        namespace copying = detail::copy_shaders;
        namespace wide = detail::wide_picture_shaders;
        namespace wide_copying = detail::wide_copy_shaders;

        if (format != media::frame_format::nv12) {
            auto layout = gpu::vk::set_layout::make(device, {
                                                                .bindings = wide::set_0::bindings(),
                                                                .pushed = true,
                                                                .name = "wide input picture planes",
                                                            });
            if (!layout) {
                return std::unexpected(std::move(layout).error());
            }

            const auto shader = wide::compute();
            if (!shader) {
                return std::unexpected(shader.error());
            }

            auto pipeline =
                gpu::vk::compute_pipeline::make(device, {
                                                            .shader = *shader,
                                                            .sets = {*layout},
                                                            .push_constant_size = sizeof(wide::constants),
                                                            .name = "picture to wide input picture",
                                                        });
            if (!pipeline) {
                return std::unexpected(std::move(pipeline).error());
            }

            auto copy_layout =
                gpu::vk::set_layout::make(device, {
                                                      .bindings = wide_copying::set_0::bindings(),
                                                      .pushed = true,
                                                      .name = "wide frame and input picture planes",
                                                  });
            if (!copy_layout) {
                return std::unexpected(std::move(copy_layout).error());
            }

            const auto copier = wide_copying::compute();
            if (!copier) {
                return std::unexpected(copier.error());
            }

            return gpu::vk::compute_pipeline::make(device,
                                                   {
                                                       .shader = *copier,
                                                       .sets = {*copy_layout},
                                                       .push_constant_size = sizeof(wide_copying::constants),
                                                       .name = "frame to wide input picture",
                                                   })
                .transform([&](gpu::vk::compute_pipeline copy) -> picture_pass {
                    return picture_pass{*std::move(layout),
                                        *std::move(pipeline),
                                        *std::move(copy_layout),
                                        std::move(copy),
                                        format,
                                        matrix,
                                        siting};
                });
        }

        auto layout = gpu::vk::set_layout::make(device, {
                                                            .bindings = shaders::set_0::bindings(),
                                                            .pushed = true,
                                                            .name = "input picture planes",
                                                        });
        if (!layout) {
            return std::unexpected(std::move(layout).error());
        }

        const auto shader = shaders::compute();
        if (!shader) {
            return std::unexpected(shader.error());
        }

        auto pipeline =
            gpu::vk::compute_pipeline::make(device, {
                                                        .shader = *shader,
                                                        .sets = {*layout},
                                                        .push_constant_size = sizeof(shaders::constants),
                                                        .name = "picture to input picture",
                                                    });
        if (!pipeline) {
            return std::unexpected(std::move(pipeline).error());
        }

        auto copy_layout = gpu::vk::set_layout::make(device, {
                                                                 .bindings = copying::set_0::bindings(),
                                                                 .pushed = true,
                                                                 .name = "frame and input picture planes",
                                                             });
        if (!copy_layout) {
            return std::unexpected(std::move(copy_layout).error());
        }

        const auto copier = copying::compute();
        if (!copier) {
            return std::unexpected(copier.error());
        }

        return gpu::vk::compute_pipeline::make(device,
                                               {
                                                   .shader = *copier,
                                                   .sets = {*copy_layout},
                                                   .push_constant_size = sizeof(copying::constants),
                                                   .name = "frame to input picture",
                                               })
            .transform([&](gpu::vk::compute_pipeline copy) -> picture_pass {
                return picture_pass{*std::move(layout),
                                    *std::move(pipeline),
                                    *std::move(copy_layout),
                                    std::move(copy),
                                    format,
                                    matrix,
                                    siting};
            });
    }

    auto picture_pass::record(gpu::vk::commands& commands, const gpu::vk::image& source,
                              const detail::input_picture& picture) const -> std::expected<void, rei::error> {
        namespace shaders = detail::picture_shaders;
        namespace wide = detail::wide_picture_shaders;

        const auto format = source.format();
        const auto on_column =
            m_siting == media::chroma_siting::left || m_siting == media::chroma_siting::top_left ? 1U : 0U;
        const auto on_row = m_siting == media::chroma_siting::top_left ? 1U : 0U;
        if (m_format != media::frame_format::nv12) {
            if (!std::ranges::contains(wide_sources, format)) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format(
                        "the picture is in VkFormat {}, and an encoder of 10-bit frames takes "
                        "a2b10g10r10 or a2r10g10b10 unorm, r16g16b16a16 unorm or sfloat, r32g32b32a32 "
                        "sfloat, or b10g11r11 or e5b9g9r9 ufloat pictures",
                        std::to_underlying(format)),
                });
            }

            const auto bt2020 = m_matrix == media::matrix::bt2020;
            const auto extent = picture.image.extent();
            commands.claim(picture.image);
            auto pass = commands.compute({.name = "wide input picture"});
            pass.bind(m_pipeline);
            pass.push_descriptors(
                wide::set_0{.source = source, .luma = picture.luma, .chroma = picture.chroma});
            pass.push_constants(wide::constants{
                .red = bt2020 ? 0.2627f : 0.2126f,
                .blue = bt2020 ? 0.0593f : 0.0722f,
                .on_column = on_column,
                .on_row = on_row,
            });
            pass.dispatch((extent.width + 15) / 16, (extent.height + 15) / 16);
            return {};
        }

        const auto encoded =
            format == gpu::vk::format::r8g8b8a8_unorm || format == gpu::vk::format::b8g8r8a8_unorm;
        const auto decoded =
            format == gpu::vk::format::r8g8b8a8_srgb || format == gpu::vk::format::b8g8r8a8_srgb;
        if (!encoded && !decoded) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "the picture is in VkFormat {}, and an encoder takes r8g8b8a8 or b8g8r8a8 pictures, "
                    "unorm or srgb",
                    std::to_underlying(format)),
            });
        }

        const auto extent = picture.image.extent();
        commands.claim(picture.image);
        {
            auto pass = commands.compute({.name = "input picture"});
            pass.bind(m_pipeline);
            pass.push_descriptors(
                shaders::set_0{.source = source, .luma = picture.luma, .chroma = picture.chroma});
            pass.push_constants(shaders::constants{
                .decodes = decoded ? 1U : 0U,
                .on_column = on_column,
                .on_row = on_row,
            });
            pass.dispatch((extent.width + 15) / 16, (extent.height + 15) / 16);
        }

        return {};
    }

    auto picture_pass::copy(gpu::vk::commands& commands, const gpu::vk::image& frame, VkExtent2D extent,
                            const detail::input_picture& picture) const -> std::expected<void, rei::error> {
        const auto wide = m_format != media::frame_format::nv12;
        const auto luma = gpu::vk::image_view::make(
            frame, {.plane = 0, .format = wide ? std::optional{gpu::vk::format::r16_uint} : std::nullopt});
        if (!luma) {
            return std::unexpected(luma.error());
        }
        const auto chroma = gpu::vk::image_view::make(
            frame, {.plane = 1, .format = wide ? std::optional{gpu::vk::format::r16g16_uint} : std::nullopt});
        if (!chroma) {
            return std::unexpected(chroma.error());
        }

        const auto coded = picture.image.extent();
        commands.claim(picture.image);
        auto pass = commands.compute({.name = "frame into input picture"});
        pass.bind(m_copy);
        if (wide) {
            pass.push_descriptors(detail::wide_copy_shaders::set_0{
                .frame_luma = *luma,
                .frame_chroma = *chroma,
                .luma = picture.luma,
                .chroma = picture.chroma,
            });
            pass.push_constants(
                detail::wide_copy_shaders::constants{.width = extent.width, .height = extent.height});
        } else {
            pass.push_descriptors(detail::copy_shaders::set_0{
                .frame_luma = *luma,
                .frame_chroma = *chroma,
                .luma = picture.luma,
                .chroma = picture.chroma,
            });
            pass.push_constants(
                detail::copy_shaders::constants{.width = extent.width, .height = extent.height});
        }
        pass.dispatch((coded.width + 15) / 16, (coded.height + 15) / 16);
        return {};
    }
} // namespace rei::media::vk::detail
