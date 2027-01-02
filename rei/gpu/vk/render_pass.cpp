#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/detail/access.hpp"
#include "rei/gpu/vk/detail/formats.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/error_code.hpp"

namespace rei::gpu::vk {
    namespace {
        constexpr auto color_channels = std::array<std::string_view, 4>{"red", "green", "blue", "alpha"};
        constexpr auto bits_of_a_clear_value = 32;
    } // namespace

    auto commands::render(const vk::render_options& options) -> vk::render_pass {
        if (!m_state) {
            return vk::render_pass{*this};
        }

        auto& self = *m_state;

        if (!self.allowed("render")) {
            return vk::render_pass{*this};
        }

        auto scope = state::render_scope{};
        scope.kind = "render pass";
        scope.name = options.name;
        if (self.device->tracing || self.device->labeling) {
            scope.workflow = options.name.empty() ? "render" : std::format("render {}", options.name);
        }
        scope.bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;

        constexpr auto unbounded = std::numeric_limits<std::uint32_t>::max();
        auto extent = vk::extent{.width = unbounded, .height = unbounded};
        auto layers = std::optional<std::uint32_t>{};
        auto samples = std::optional<std::uint32_t>{};

        const auto admit = [&](const vk::image_view& target, vk::image_usage usage,
                               bool resolving) -> std::shared_ptr<image::state> {
            const auto verb = std::string_view{resolving ? "resolve into" : "render into"};
            if (!self.usable(target.m_state,
                             resolving ? "resolve into an image view in a render pass"
                                       : "render into an image view in a render pass",
                             "image view")) {
                return nullptr;
            }

            const auto& view = *target.m_state;
            const auto call = [&] -> std::string {
                return std::format("{} {} in {}", verb, view.quoted(), scope.label());
            };
            auto image = self.alive(call, view);
            if (!image) {
                return nullptr;
            }

            const auto coloring = usage == vk::image_usage::color_attachment;
            const auto format = detail::info_of(view.format);
            const auto wanted = resolving ? std::optional<std::uint32_t>{1} : samples;

            if (!vk::has(image->usage, usage)) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("{}: its usage lacks {}", call(),
                                      coloring ? "color_attachment" : "depth_stencil_attachment"));
                return nullptr;
            }
            if (const auto planes = detail::info_of(image->format).planes.size(); planes > 0 && !view.plane) {
                self.fail(
                    vk::error_code::invalid_argument,
                    std::format("{}: a pass renders into {} one plane at a time, so render into a view of "
                                "one of its {} planes",
                                call(), detail::quoted(image->name, "image"), planes));
                return nullptr;
            }
            if ((format.aspects & (coloring ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT)) == 0) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("{}: {} has no {}", call(), format.name, coloring ? "color" : "depth"));
                return nullptr;
            }
            if (view.range.levelCount != 1 || image->extent.depth != 1) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("{}: a target is a view of one mip level of a 2D image, and this one "
                                      "has {} levels and a depth of {}",
                                      call(), view.range.levelCount, image->extent.depth));
                return nullptr;
            }
            if (layers && view.range.layerCount != *layers) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("{}: it has {} array layers, and the targets before it have {}", call(),
                                      view.range.layerCount, *layers));
                return nullptr;
            }
            if (wanted && image->samples != *wanted) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("{}: it has {} samples, and {} {}", call(), image->samples,
                                      resolving ? "a resolve target has" : "the targets before it have",
                                      *wanted));
                return nullptr;
            }

            extent.width = std::min(extent.width, view.extent.width);
            extent.height = std::min(extent.height, view.extent.height);
            layers = view.range.layerCount;
            if (!resolving) {
                samples = image->samples;
            }

            return image;
        };

        auto colors = std::vector<VkRenderingAttachmentInfo>{};
        for (const auto& target : options.color) {
            const auto& attachment = target.target.get();
            const auto image = admit(attachment, vk::image_usage::color_attachment, false);
            if (!image) {
                return vk::render_pass{*this};
            }

            const auto format = detail::info_of(attachment.m_state->format);
            const auto is_signed = format.numeric == detail::numeric::sint;
            const auto cleared_channels = target.load == vk::load_op::clear ? color_channels.size() : 0uz;
            auto clear = VkClearColorValue{};
            for (auto channel = 0uz; channel < cleared_channels; channel++) {
                const auto value = target.clear[channel];
                if (format.numeric == detail::numeric::floating) {
                    clear.float32[channel] = static_cast<float>(value);
                    continue;
                }
                if (format.color_bits[channel] == 0) {
                    continue;
                }

                const auto bits = std::min<std::int32_t>(format.color_bits[channel], bits_of_a_clear_value);
                const auto most = std::ldexp(1.0, is_signed ? bits - 1 : bits) - 1.0;
                const auto least = is_signed ? -most - 1.0 : 0.0;
                if (!(value >= least && value <= most) || std::trunc(value) != value) {
                    self.fail(vk::error_code::invalid_argument,
                              std::format("render into {} in {}: it is cleared to {} in {}, where {} takes "
                                          "whole numbers from {} to {}",
                                          attachment.m_state->quoted(), scope.label(), value,
                                          color_channels[channel], format.name, least, most));
                    return vk::render_pass{*this};
                }
                if (is_signed) {
                    clear.int32[channel] = static_cast<std::int32_t>(value);
                } else {
                    clear.uint32[channel] = static_cast<std::uint32_t>(value);
                }
            }

            scope.formats.color.push_back(attachment.m_state->format);
            scope.targets.push_back({
                .image = image,
                .range = attachment.m_state->range,
                .needed = vk::access::color_attachment,
                .overwritten = target.load != vk::load_op::load && !attachment.m_state->plane,
                .wrote = true,
            });
            colors.push_back({
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = attachment.handle(),
                .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                .loadOp = static_cast<VkAttachmentLoadOp>(target.load),
                .storeOp = static_cast<VkAttachmentStoreOp>(target.store),
                .clearValue = {.color = clear},
            });

            if (!target.resolve) {
                continue;
            }

            const auto& resolve = target.resolve->get();
            const auto resolved = admit(resolve, vk::image_usage::color_attachment, true);
            if (!resolved) {
                return vk::render_pass{*this};
            }
            if (image->samples == 1 || resolved->format != image->format) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("resolve into {} in {}: it takes a multisampled target of its own "
                                      "format, and {} is {} with {} samples",
                                      resolve.m_state->quoted(), scope.label(), attachment.m_state->quoted(),
                                      detail::info_of(image->format).name, image->samples));
                return vk::render_pass{*this};
            }

            scope.targets.push_back({
                .image = resolved,
                .range = resolve.m_state->range,
                .needed = vk::access::color_attachment,
                .overwritten = true,
                .wrote = true,
            });
            colors.back().resolveMode = detail::info_of(image->format).numeric == detail::numeric::floating
                                            ? VK_RESOLVE_MODE_AVERAGE_BIT
                                            : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            colors.back().resolveImageView = resolve.handle();
            colors.back().resolveImageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
        }

        auto depth = VkRenderingAttachmentInfo{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        auto stencil = VkRenderingAttachmentInfo{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (options.depth) {
            const auto& target = *options.depth;
            const auto& attachment = target.target.get();
            const auto image = admit(attachment, vk::image_usage::depth_stencil_attachment, false);
            if (!image) {
                return vk::render_pass{*this};
            }

            const auto needed = target.read_only ? vk::access::depth_read : vk::access::depth_attachment;
            const auto has_stencil =
                (detail::info_of(image->format).aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
            if (target.stencil && !has_stencil) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("render into {} in {}: {} has no stencil", attachment.m_state->quoted(),
                                      scope.label(), detail::info_of(image->format).name));
                return vk::render_pass{*this};
            }

            const auto keeps_stencil =
                has_stencil && (!target.stencil || target.stencil->load == vk::load_op::load);
            scope.formats.depth = image->format;
            scope.formats.stencil = target.stencil.has_value();
            scope.targets.push_back({
                .image = image,
                .range = attachment.m_state->range,
                .needed = needed,
                .overwritten = !target.read_only && target.load != vk::load_op::load && !keeps_stencil,
                .wrote = !target.read_only,
            });

            depth.imageView = attachment.handle();
            depth.imageLayout = detail::use_of(needed).layout;
            depth.loadOp =
                target.read_only ? VK_ATTACHMENT_LOAD_OP_LOAD : static_cast<VkAttachmentLoadOp>(target.load);
            depth.storeOp = target.read_only ? VK_ATTACHMENT_STORE_OP_NONE
                                             : static_cast<VkAttachmentStoreOp>(target.store);
            depth.clearValue = {.depthStencil = {.depth = target.clear}};

            if (target.stencil) {
                stencil.imageView = depth.imageView;
                stencil.imageLayout = depth.imageLayout;
                stencil.loadOp = target.read_only ? VK_ATTACHMENT_LOAD_OP_LOAD
                                                  : static_cast<VkAttachmentLoadOp>(target.stencil->load);
                stencil.storeOp = target.read_only ? VK_ATTACHMENT_STORE_OP_NONE
                                                   : static_cast<VkAttachmentStoreOp>(target.stencil->store);
                stencil.clearValue = {.depthStencil = {.stencil = target.stencil->clear}};
            }
        }

        const auto& limits = self.device->limits;
        if (scope.targets.empty() || colors.size() > limits.maxColorAttachments) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{}: it has {} color targets and {} depth target, and it needs a target "
                                  "and at most {} color targets",
                                  scope.label(), colors.size(), options.depth ? "a" : "no",
                                  limits.maxColorAttachments));
            return vk::render_pass{*this};
        }

        const auto area = options.area.value_or(vk::area{.width = extent.width, .height = extent.height});
        if (area.x < 0 || area.y < 0 || area.width == 0 || area.height == 0 ||
            !detail::fits(extent.width, static_cast<std::uint32_t>(area.x), area.width) ||
            !detail::fits(extent.height, static_cast<std::uint32_t>(area.y), area.height)) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{}: the area {}x{} at {},{} isn't inside its targets of {}x{}",
                                  scope.label(), area.width, area.height, area.x, area.y, extent.width,
                                  extent.height));
            return vk::render_pass{*this};
        }

        scope.formats.samples = *samples;

        self.begin(scope.workflow);
        for (const auto& target : scope.targets) {
            const auto size = target.image->extent_of(target.range.baseMipLevel);
            const auto whole =
                area.x == 0 && area.y == 0 && area.width == size.width && area.height == size.height;
            self.enter(scope.workflow, *target.image, target.range, target.needed,
                       target.overwritten && whole);
        }
        if (self.device->storage_writers > 0) {
            self.add(scope.workflow,
                     {.target = "memory", .from = detail::earlier_work, .to = detail::render_work});
            scope.waited = true;
        }
        if (!self.flush(scope.workflow)) {
            self.end();
            return vk::render_pass{*this};
        }

        const auto rectangle = VkRect2D{
            .offset = {.x = area.x, .y = area.y},
            .extent = {.width = area.width, .height = area.height},
        };
        const auto info = VkRenderingInfo{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = rectangle,
            .layerCount = *layers,
            .colorAttachmentCount = static_cast<std::uint32_t>(colors.size()),
            .pColorAttachments = colors.data(),
            .pDepthAttachment = options.depth ? &depth : nullptr,
            .pStencilAttachment = scope.formats.stencil ? &stencil : nullptr,
        };
        const auto viewport = VkViewport{
            .width = static_cast<float>(extent.width),
            .height = static_cast<float>(extent.height),
            .maxDepth = 1.0f,
        };
        self.device->table.vkCmdBeginRendering(self.pool.buffer, &info);
        self.device->table.vkCmdSetViewport(self.pool.buffer, 0, 1, &viewport);
        self.device->table.vkCmdSetScissor(self.pool.buffer, 0, 1, &rectangle);

        self.render.emplace(std::move(scope));

        return vk::render_pass{*this};
    }

    render_pass::render_pass(vk::commands& commands) noexcept : m_commands(commands) {}

    render_pass::~render_pass() {
        end();
    }

    auto render_pass::_open(std::string_view call) -> bool {
        return m_commands.m_state && m_commands.m_state->inside(m_open, call, "render pass");
    }

    auto render_pass::_drawing(std::string_view call) -> bool {
        if (!_open(call)) {
            return false;
        }

        auto& self = *m_commands.m_state;
        if (!self.readable(*self.render, call)) {
            return false;
        }

        auto& scope = *self.render;
        const auto& pipeline = *scope.pipeline;

        for (auto binding = 0U; binding < scope.vertex_inputs; binding++) {
            if (binding >= scope.vertex_buffers.size() || !scope.vertex_buffers[binding]) {
                self.fail(vk::error_code::invalid_argument,
                          std::format("{} in {}: {} reads vertex buffer {}, and none is bound there", call,
                                      scope.label(), detail::quoted(pipeline.name, pipeline.kind), binding));
                return false;
            }
        }
        if (pipeline.writes && !scope.waited) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{} in {}: {} writes storage and was made after the pass began", call,
                                  scope.label(), detail::quoted(pipeline.name, pipeline.kind)));
            return false;
        }

        scope.wrote = scope.wrote || pipeline.writes;

        return true;
    }

    auto render_pass::_drawing_indirect(std::string_view call, const vk::buffer& arguments,
                                        std::uint64_t offset, std::uint32_t count, std::uint64_t stride)
        -> bool {
        if (!_open(call)) {
            return false;
        }

        auto& self = *m_commands.m_state;
        if (!self.usable(arguments.m_state, call, "buffer")) {
            return false;
        }

        const auto& buffer = *arguments.m_state;
        const auto& context = *self.device;
        if (!vk::has(buffer.usage, vk::buffer_usage::indirect_buffer) || offset % 4 != 0 ||
            !detail::fits(buffer.size, offset, count * stride)) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{} in {}: {} needs the indirect_buffer usage and {} bytes at an offset "
                                  "that is a multiple of 4, and it has {} at offset {}",
                                  call, self.render->label(), detail::quoted(buffer.name, "buffer"),
                                  count * stride, buffer.size, offset));
            return false;
        }
        if (count > context.limits.maxDrawIndirectCount ||
            (count > 1 && !context.features[std::to_underlying(vk::feature::multi_draw_indirect)])) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("{} in {}: {} draws, and '{}' allows {} with the feature "
                                  "multi_draw_indirect and 1 without",
                                  call, self.render->label(), count, context.physical.name,
                                  context.limits.maxDrawIndirectCount));
            return false;
        }

        return _drawing(call);
    }

    auto render_pass::push_constants(std::span<const std::byte> data) -> void {
        if (_open("push_constants")) {
            m_commands.m_state->push_constants(*m_commands.m_state->render, data);
        }
    }

    auto render_pass::bind(const vk::graphics_pipeline& pipeline) -> void {
        if (!_open("bind")) {
            return;
        }

        auto& self = *m_commands.m_state;
        if (!self.usable(pipeline.m_state, "bind in a render pass", "graphics pipeline")) {
            return;
        }

        auto& scope = *self.render;
        const auto& bound = *pipeline.m_state;

        if (!bound.adopted && bound.targets != scope.formats) {
            const auto describe = [](const detail::target_formats& formats) -> std::string {
                return std::format(
                    "color [{}], depth {}{}, {} samples",
                    formats.color | std::views::transform([](vk::format format) -> std::string_view {
                        return detail::info_of(format).name;
                    }) | std::views::join_with(std::string_view{", "}) |
                        std::ranges::to<std::string>(),
                    formats.depth ? detail::info_of(*formats.depth).name : "none",
                    formats.stencil ? " with stencil" : "", formats.samples);
            };
            self.fail(vk::error_code::invalid_argument,
                      std::format("bind of {} in {}: it was made for {}, and the pass has {}",
                                  detail::quoted(bound.name, bound.kind), scope.label(),
                                  describe(bound.targets), describe(scope.formats)));
            return;
        }

        scope.pipeline = pipeline.m_state;
        scope.sets.resize(std::max(scope.sets.size(), bound.sets.size()));
        scope.vertex_inputs = bound.vertex_inputs;

        self.device->table.vkCmdBindPipeline(self.pool.buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, bound.handle);
        if (bound.blends_with_constants) {
            self.device->table.vkCmdSetBlendConstants(self.pool.buffer, scope.blend_constants.data());
        }
        if (bound.targets.stencil) {
            self.device->table.vkCmdSetStencilReference(self.pool.buffer, VK_STENCIL_FACE_FRONT_AND_BACK,
                                                        scope.stencil_reference);
        }
    }

    auto render_pass::bind(std::uint32_t set, const vk::descriptor_set& descriptors) -> void {
        if (!_open("bind")) {
            return;
        }

        auto& self = *m_commands.m_state;
        if (self.usable(descriptors.m_state, "bind in a render pass", "descriptor set")) {
            self.bind(*self.render, set, descriptors.m_state);
        }
    }

    auto render_pass::push_descriptors(std::uint32_t set, std::initializer_list<vk::descriptor> descriptors)
        -> void {
        push_descriptors(set, std::span{descriptors.begin(), descriptors.size()});
    }

    auto render_pass::push_descriptors(std::uint32_t set, std::span<const vk::descriptor> descriptors)
        -> void {
        if (_open("push_descriptors")) {
            m_commands.m_state->push_descriptors(*m_commands.m_state->render, set, descriptors);
        }
    }

    auto render_pass::bind_vertex_buffer(std::uint32_t binding, const vk::buffer& buffer,
                                         std::uint64_t offset) -> void {
        if (!_open("bind_vertex_buffer")) {
            return;
        }

        auto& self = *m_commands.m_state;
        if (!self.usable(buffer.m_state, "bind_vertex_buffer in a render pass", "buffer")) {
            return;
        }

        auto& scope = *self.render;
        const auto& bound = *buffer.m_state;
        const auto& context = *self.device;

        if (binding >= context.limits.maxVertexInputBindings) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("bind_vertex_buffer in {}: binding {}, and '{}' has {}", scope.label(),
                                  binding, context.physical.name, context.limits.maxVertexInputBindings));
            return;
        }
        if (!vk::has(bound.usage, vk::buffer_usage::vertex_buffer) || offset >= bound.size) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("bind_vertex_buffer in {}: {} needs the vertex_buffer usage and bytes "
                                  "past offset {}, and it has {}",
                                  scope.label(), detail::quoted(bound.name, "buffer"), offset, bound.size));
            return;
        }

        scope.vertex_buffers.resize(std::max<std::size_t>(scope.vertex_buffers.size(), binding + 1));
        scope.vertex_buffers[binding] = true;

        context.table.vkCmdBindVertexBuffers(self.pool.buffer, binding, 1, &bound.handle, &offset);
    }

    auto render_pass::bind_index_buffer(const vk::buffer& buffer, vk::index_type type, std::uint64_t offset)
        -> void {
        if (!_open("bind_index_buffer")) {
            return;
        }

        auto& self = *m_commands.m_state;
        if (!self.usable(buffer.m_state, "bind_index_buffer in a render pass", "buffer")) {
            return;
        }

        auto& scope = *self.render;
        const auto& bound = *buffer.m_state;
        const auto size = type == vk::index_type::uint16 ? std::uint32_t{2} : std::uint32_t{4};

        if (!vk::has(bound.usage, vk::buffer_usage::index_buffer) || offset % size != 0 ||
            offset >= bound.size) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("bind_index_buffer in {}: {} needs the index_buffer usage and bytes past "
                                  "an offset that is a multiple of {}, and it has {} at offset {}",
                                  scope.label(), detail::quoted(bound.name, "buffer"), size, bound.size,
                                  offset));
            return;
        }

        scope.index_buffer = true;

        self.device->table.vkCmdBindIndexBuffer(self.pool.buffer, bound.handle, offset,
                                                static_cast<VkIndexType>(type));
    }

    auto render_pass::viewport(const vk::area& area, float min_depth, float max_depth) -> void {
        if (!_open("viewport")) {
            return;
        }

        const auto& self = *m_commands.m_state;
        const auto viewport = VkViewport{
            .x = static_cast<float>(area.x),
            .y = static_cast<float>(area.y),
            .width = static_cast<float>(area.width),
            .height = static_cast<float>(area.height),
            .minDepth = min_depth,
            .maxDepth = max_depth,
        };
        self.device->table.vkCmdSetViewport(self.pool.buffer, 0, 1, &viewport);
    }

    auto render_pass::scissor(const vk::area& area) -> void {
        if (!_open("scissor")) {
            return;
        }

        const auto& self = *m_commands.m_state;
        const auto rectangle = VkRect2D{
            .offset = {.x = area.x, .y = area.y},
            .extent = {.width = area.width, .height = area.height},
        };
        self.device->table.vkCmdSetScissor(self.pool.buffer, 0, 1, &rectangle);
    }

    auto render_pass::blend_constants(const std::array<float, 4>& constants) -> void {
        if (!_open("blend_constants")) {
            return;
        }

        auto& self = *m_commands.m_state;
        self.render->blend_constants = constants;
        self.device->table.vkCmdSetBlendConstants(self.pool.buffer, constants.data());
    }

    auto render_pass::stencil_reference(std::uint8_t reference) -> void {
        if (!_open("stencil_reference")) {
            return;
        }

        auto& self = *m_commands.m_state;
        self.render->stencil_reference = reference;
        self.device->table.vkCmdSetStencilReference(self.pool.buffer, VK_STENCIL_FACE_FRONT_AND_BACK,
                                                    reference);
    }

    auto render_pass::draw(const vk::draw_options& options) -> void {
        if (!_drawing("draw")) {
            return;
        }

        const auto& self = *m_commands.m_state;
        self.device->table.vkCmdDraw(self.pool.buffer, options.vertices, options.instances,
                                     options.first_vertex, options.first_instance);
    }

    auto render_pass::draw_indexed(const vk::draw_indexed_options& options) -> void {
        if (!_drawing("draw_indexed")) {
            return;
        }

        auto& self = *m_commands.m_state;
        if (!self.render->index_buffer) {
            self.fail(vk::error_code::invalid_argument,
                      std::format("draw_indexed in {}: no index buffer is bound", self.render->label()));
            return;
        }

        self.device->table.vkCmdDrawIndexed(self.pool.buffer, options.indices, options.instances,
                                            options.first_index, options.vertex_offset,
                                            options.first_instance);
    }

    auto render_pass::draw_indirect(const vk::buffer& arguments, std::uint64_t offset, std::uint32_t count)
        -> void {
        if (!_drawing_indirect("draw_indirect", arguments, offset, count, sizeof(VkDrawIndirectCommand))) {
            return;
        }

        const auto& self = *m_commands.m_state;
        self.device->table.vkCmdDrawIndirect(self.pool.buffer, arguments.handle(), offset, count,
                                             sizeof(VkDrawIndirectCommand));
    }

    auto render_pass::draw_indexed_indirect(const vk::buffer& arguments, std::uint64_t offset,
                                            std::uint32_t count) -> void {
        if (!_drawing_indirect("draw_indexed_indirect", arguments, offset, count,
                               sizeof(VkDrawIndexedIndirectCommand))) {
            return;
        }

        auto& self = *m_commands.m_state;
        if (!self.render->index_buffer) {
            self.fail(
                vk::error_code::invalid_argument,
                std::format("draw_indexed_indirect in {}: no index buffer is bound", self.render->label()));
            return;
        }

        self.device->table.vkCmdDrawIndexedIndirect(self.pool.buffer, arguments.handle(), offset, count,
                                                    sizeof(VkDrawIndexedIndirectCommand));
    }

    auto render_pass::end() -> void {
        if (!std::exchange(m_open, false) || !m_commands.m_state || m_commands.m_state->failure) {
            return;
        }

        auto& self = *m_commands.m_state;
        const auto& scope = *self.render;

        self.device->table.vkCmdEndRendering(self.pool.buffer);
        for (const auto& target : scope.targets) {
            self.leave(scope.workflow, *target.image, target.range, target.needed, target.wrote);
        }
        if (scope.wrote) {
            self.add(scope.workflow,
                     {.target = "memory", .from = detail::render_writes, .to = detail::later_work});
        }

        self.render.reset();
        self.end();
    }
} // namespace rei::gpu::vk
