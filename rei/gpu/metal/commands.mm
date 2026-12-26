#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/commands.hpp"
#include "rei/gpu/metal/detail/state.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    namespace {
        constexpr auto most_pushed_bytes = 4096uz;
    } // namespace

    commands::state::~state() {
        @autoreleasepool {
            [encoder endEncoding];
            encoder = nil;
            buffer = nil;
        }
        device->recordings--;
    }

    auto commands::state::fail(std::string detail) -> void {
        if (!failure) {
            failure = rei::error{metal::error_code::invalid_argument, std::move(detail)};
        }
    }

    auto commands::state::accepts(std::string_view call, std::uint32_t index) -> bool {
        if (index >= detail::most_bindings) {
            fail(std::format("{} in {}: index {}, and Metal binds buffers at 0 to {}", call,
                             detail::quoted(name, "submission"), index, detail::most_bindings - 1));
        }

        return !failure;
    }

    commands::commands(std::unique_ptr<commands::state> state) noexcept : m_state(std::move(state)) {}

    commands::commands(commands&& other) noexcept = default;

    auto commands::operator=(commands&& other) noexcept -> commands& = default;

    commands::~commands() = default;

    auto commands::bind(const metal::compute_pipeline& pipeline) -> void {
        if (!m_state || m_state->failure) {
            return;
        }

        m_state->pipeline = pipeline.m_state;
        [m_state->encoder setComputePipelineState:pipeline.m_state->pipeline];
    }

    auto commands::bind(std::uint32_t index, const metal::buffer& buffer, std::uint64_t offset) -> void {
        if (!m_state || !m_state->accepts("bind", index)) {
            return;
        }

        const auto size = buffer.size();
        if (offset >= size) {
            m_state->fail(std::format("bind in {}: offset {} is past the end of {} at {}",
                                      detail::quoted(m_state->name, "submission"), offset,
                                      detail::quoted(buffer.m_state->name, "buffer"), size));
            return;
        }

        m_state->bound[index] = commands::state::bound_range{.offset = offset, .size = size - offset};
        [m_state->encoder setBuffer:buffer.m_state->buffer offset:offset atIndex:index];
    }

    auto commands::push(std::uint32_t index, std::span<const std::byte> bytes) -> void {
        if (!m_state || !m_state->accepts("push", index)) {
            return;
        }

        if (bytes.empty() || bytes.size() > most_pushed_bytes) {
            m_state->fail(std::format("push in {}: {} bytes for buffer {}, and Metal takes 1 to {}",
                                      detail::quoted(m_state->name, "submission"), bytes.size(), index,
                                      most_pushed_bytes));
            return;
        }

        m_state->bound[index] = commands::state::bound_range{.offset = 0, .size = bytes.size()};
        [m_state->encoder setBytes:bytes.data() length:bytes.size() atIndex:index];
    }

    auto commands::dispatch(std::uint32_t groups_x, std::uint32_t groups_y, std::uint32_t groups_z) -> void {
        if (!m_state || m_state->failure) {
            return;
        }

        auto& self = *m_state;
        if (!self.pipeline) {
            self.fail(std::format("dispatch in {}: no compute pipeline is bound",
                                  detail::quoted(self.name, "submission")));
            return;
        }

        for (const auto& binding : self.pipeline->bindings) {
            const auto& range = self.bound[binding.index];
            if (!range) {
                self.fail(std::format("dispatch of {}: nothing is bound to buffer {} ('{}')",
                                      detail::quoted(self.pipeline->name, "compute pipeline"), binding.index,
                                      binding.name));
                return;
            }
            if (range->size < binding.size || range->offset % binding.alignment != 0) {
                self.fail(std::format("dispatch of {}: buffer {} ('{}') has {} bytes from offset {}, and the "
                                      "shader reads {} at a multiple of {}",
                                      detail::quoted(self.pipeline->name, "compute pipeline"), binding.index,
                                      binding.name, range->size, range->offset, binding.size,
                                      binding.alignment));
                return;
            }
        }

        if (groups_x > 0 && groups_y > 0 && groups_z > 0) {
            [self.encoder dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, groups_z)
                         threadsPerThreadgroup:self.pipeline->threads];
        }
    }

    auto commands::barrier() -> void {
        if (m_state) {
            [m_state->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
} // namespace rei::gpu::metal
