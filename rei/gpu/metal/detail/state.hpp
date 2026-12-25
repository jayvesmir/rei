#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/commands.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    namespace detail {
        inline constexpr auto most_bindings = std::uint32_t{31};
        inline constexpr auto most_command_buffers = std::uint32_t{1024};

        inline auto quoted(std::string_view name, std::string_view kind) -> std::string {
            return name.empty() ? std::format("an unnamed {}", kind) : std::format("{} '{}'", kind, name);
        }

        inline auto utf8(std::string_view text) -> NSString* {
            return
                [[NSString alloc] initWithBytes:text.data() length:text.size() encoding:NSUTF8StringEncoding];
        }

        inline auto string_of(NSString* text) -> std::string {
            const auto* const bytes = text.UTF8String;
            return bytes != nullptr ? bytes : "";
        }

        inline auto reason(NSError* problem) -> std::string {
            return problem != nil ? detail::string_of(problem.localizedDescription) : "Metal gives no reason";
        }
    } // namespace detail

    struct device::state {
        struct failed_submission {
            metal::ticket ticket;
            rei::error error;
        };

        id<MTLDevice> device;
        id<MTLCommandQueue> queue;
        id<MTLSharedEvent> event;
        id<MTLComputePipelineState> finish;
        id<MTLBuffer> finished;
        std::string name;
        metal::limits limits{};
        std::atomic<std::uint32_t> recordings;

        std::mutex submitting;
        std::atomic<metal::ticket> submitted;
        metal::ticket outside{};

        std::mutex completing;
        std::condition_variable completed;
        std::vector<metal::ticket> running;
        std::optional<failed_submission> failure;

        ~state();

        [[nodiscard]] auto ran_to_its_end(metal::ticket ticket) const -> bool;
        [[nodiscard]] auto begin() -> std::expected<metal::ticket, rei::error>;
        auto end(metal::ticket ticket, std::optional<rei::error> error) -> void;
    };

    struct buffer::state {
        id<MTLBuffer> buffer;
        std::string name;

        ~state();
    };

    struct compute_pipeline::state {
        id<MTLComputePipelineState> pipeline;
        MTLSize threads;
        std::vector<metal::shader_binding> bindings;
        std::string name;

        ~state();
    };

    struct commands::state {
        struct bound_range {
            std::uint64_t offset;
            std::uint64_t size;
        };

        std::shared_ptr<device::state> device;
        std::string name;
        id<MTLCommandBuffer> buffer;
        id<MTLComputeCommandEncoder> encoder;
        std::shared_ptr<const compute_pipeline::state> pipeline;
        std::array<std::optional<bound_range>, detail::most_bindings> bound{};
        std::optional<rei::error> failure;

        ~state();

        auto fail(std::string detail) -> void;
        auto accepts(std::string_view call, std::uint32_t index) -> bool;
    };
} // namespace rei::gpu::metal
