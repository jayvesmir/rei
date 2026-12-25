#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <span>
#include <utility>

#include <unistd.h>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/detail/state.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"

namespace rei::gpu::metal {
    buffer::state::~state() {
        @autoreleasepool {
            buffer = nil;
        }
    }

    buffer::buffer(std::shared_ptr<buffer::state> state) noexcept : m_state(std::move(state)) {}

    auto buffer::make(const metal::device& device, const metal::buffer_options& options)
        -> std::expected<metal::buffer, rei::error> {
        const auto what = detail::quoted(options.name, "buffer");
        const auto largest = device.limits().largest_buffer;
        if (options.size == 0 || options.size > largest) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                std::format("{}: size is {}, and '{}' has buffers of 1 to {} bytes", what, options.size,
                            device.name(), largest),
            });
        }

        @autoreleasepool {
            id<MTLBuffer> made = [device.m_state->device newBufferWithLength:options.size
                                                                     options:MTLResourceStorageModeShared];
            if (made == nil) {
                return std::unexpected(rei::error{
                    metal::error_code::out_of_memory,
                    std::format("{}: no memory for {} bytes", what, options.size),
                });
            }
            made.label = detail::utf8(options.name);

            return metal::buffer{std::make_shared<buffer::state>(made, options.name)};
        }
    }

    auto buffer::adopt(const metal::device& device, std::span<std::byte> pages,
                       std::shared_ptr<const void> owner) -> std::expected<metal::buffer, rei::error> {
        const auto page = static_cast<std::uint64_t>(getpagesize());
        const auto largest = device.limits().largest_buffer;
        if (pages.empty() || reinterpret_cast<std::uintptr_t>(pages.data()) % page != 0 ||
            pages.size() % page != 0 || pages.size() > largest) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                std::format("adopt of {} bytes at {}: it takes whole pages of {} bytes, {} bytes at most",
                            pages.size(), static_cast<const void*>(pages.data()), page, largest),
            });
        }

        const auto kept = std::move(owner);
        @autoreleasepool {
            id<MTLBuffer> made = [device.m_state->device newBufferWithBytesNoCopy:pages.data()
                                                                           length:pages.size()
                                                                          options:MTLResourceStorageModeShared
                                                                      deallocator:^(void*, NSUInteger) {
                                                                        static_cast<void>(kept);
                                                                      }];
            if (made == nil) {
                return std::unexpected(rei::error{
                    metal::error_code::invalid_argument,
                    std::format("adopt of {} bytes at {}: Metal can't map these pages", pages.size(),
                                static_cast<const void*>(pages.data())),
                });
            }

            return metal::buffer{std::make_shared<buffer::state>(made)};
        }
    }

    auto buffer::bytes() const noexcept -> std::span<std::byte> {
        return {static_cast<std::byte*>(m_state->buffer.contents), m_state->buffer.length};
    }

    auto buffer::size() const noexcept -> std::uint64_t {
        return m_state->buffer.length;
    }

    auto buffer::handle() const noexcept -> void* {
        return (__bridge void*)m_state->buffer;
    }
} // namespace rei::gpu::metal
