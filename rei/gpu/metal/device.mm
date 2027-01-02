#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/commands.hpp"
#include "rei/gpu/metal/detail/outside_work.hpp"
#include "rei/gpu/metal/detail/state.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    namespace {
        constexpr auto finish_slots = std::uint32_t{64};

        constexpr auto finish_text = std::string_view{R"(
            #include <metal_stdlib>

            kernel void finish(constant ulong& ticket [[buffer(0)]], device ulong* finished [[buffer(1)]]) {
                finished[ticket % SLOTS] = ticket;
            }
        )"};
    } // namespace

    device::state::~state() {
        @autoreleasepool {
            finished = nil;
            finish = nil;
            event = nil;
            queue = nil;
            device = nil;
        }
    }

    auto device::state::ran_to_its_end(metal::ticket ticket) const -> bool {
        const auto slots = std::span{static_cast<metal::ticket*>(finished.contents), finish_slots};

        return std::atomic_ref{slots[ticket % finish_slots]}.load(std::memory_order_acquire) == ticket;
    }

    auto device::state::begin() -> std::expected<metal::ticket, rei::error> {
        const auto lock = std::scoped_lock{completing};
        if (failure) {
            return std::unexpected(failure->error);
        }

        return running.emplace_back(submitted + 1);
    }

    auto device::state::end(metal::ticket ticket, std::optional<rei::error> error) -> void {
        {
            const auto lock = std::scoped_lock{completing};
            if (std::erase(running, ticket) == 0) {
                return;
            }
            if (error && (!failure || ticket < failure->ticket)) {
                failure = {.ticket = ticket, .error = std::move(*error)};
            }
        }
        completed.notify_all();

        if (event.signaledValue < ticket) {
            [event notifyListener:MTLSharedEventListener.sharedListener
                          atValue:ticket - 1
                            block:^(id<MTLSharedEvent> reached, std::uint64_t) {
                              reached.signaledValue = ticket;
                            }];
        }
    }

    device::device(std::shared_ptr<device::state> state) noexcept : m_state(std::move(state)) {}

    auto device::make() -> std::expected<metal::device, rei::error> {
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                return std::unexpected(rei::error{
                    metal::error_code::no_suitable_device,
                    "the system has no Metal device",
                });
            }

            return adopt((__bridge void*)device);
        }
    }

    auto device::adopt(void* handle) -> std::expected<metal::device, rei::error> {
        if (handle == nullptr) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                "adopt of a null handle, and it takes an id<MTLDevice>",
            });
        }

        @autoreleasepool {
            auto state = std::make_shared<device::state>();
            const auto device = (__bridge id<MTLDevice>)handle;
            state->device = device;
            state->queue = [device newCommandQueueWithMaxCommandBufferCount:detail::most_command_buffers];
            state->event = [device newSharedEvent];
            state->finished = [device
                newBufferWithLength:finish_slots * sizeof(metal::ticket)
                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            state->name = detail::string_of(device.name);
            if (state->queue == nil || state->event == nil || state->finished == nil) {
                return std::unexpected(rei::error{
                    metal::error_code::driver_error,
                    std::format("'{}' gave no command queue, shared event or buffer", state->name),
                });
            }

            auto adopted = metal::device{state};
            const auto finish = metal::compute_pipeline::make(
                adopted, {
                             .text = std::string{finish_text},
                             .macros = {{.name = "SLOTS", .value = std::to_string(finish_slots)}},
                             .name = "finish",
                         });
            if (!finish) {
                return std::unexpected(finish.error());
            }

            const auto working_set = std::uint64_t{device.recommendedMaxWorkingSetSize};
            state->finish = (__bridge id<MTLComputePipelineState>)finish->handle();
            state->limits = {
                .largest_buffer = device.maxBufferLength,
                .shared_memory = device.maxThreadgroupMemoryLength,
                .threads_of_a_group = static_cast<std::uint32_t>(device.maxThreadsPerThreadgroup.width),
                .lanes = finish->lanes(),
                .working_set = working_set == 0 ? std::nullopt : std::optional{working_set},
            };

            return adopted;
        }
    }

    auto device::name() const noexcept -> std::string_view {
        return m_state->name;
    }

    auto device::limits() const noexcept -> const metal::limits& {
        return m_state->limits;
    }

    auto device::record(const metal::record_options& options) const -> metal::commands {
        auto state = std::make_unique<commands::state>();
        state->device = m_state;
        state->name = options.name;
        if (m_state->recordings.fetch_add(1) >= detail::most_command_buffers) {
            state->fail(std::format("record of {}: {} recordings are open, and Metal's queue takes no more "
                                    "before one of them is submitted",
                                    detail::quoted(options.name, "submission"),
                                    detail::most_command_buffers));
            return metal::commands{std::move(state)};
        }

        const auto order = options.concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        @autoreleasepool {
            state->buffer = [m_state->queue commandBuffer];
            state->buffer.label = detail::utf8(options.name);
            state->encoder = [state->buffer computeCommandEncoderWithDispatchType:order];
        }
        if (state->encoder == nil) {
            state->failure = rei::error{
                metal::error_code::driver_error,
                std::format("record of {}: Metal gave no command encoder",
                            detail::quoted(options.name, "submission")),
            };
        }

        return metal::commands{std::move(state)};
    }

    auto device::submit(metal::commands commands, std::initializer_list<metal::ticket> after) const
        -> std::expected<metal::ticket, rei::error> {
        return submit(std::move(commands), std::span{after.begin(), after.size()});
    }

    auto device::submit(metal::commands commands, std::span<const metal::ticket> after) const
        -> std::expected<metal::ticket, rei::error> {
        if (!commands.m_state) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                "submit of commands that were already submitted or moved from",
            });
        }

        auto& recorded = *commands.m_state;
        const auto what = detail::quoted(recorded.name, "submission");
        if (recorded.device != m_state) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                std::format("{} was recorded for another device", what),
            });
        }
        if (recorded.failure) {
            return std::unexpected(std::move(*recorded.failure));
        }

        const auto state = m_state;
        const auto latest = after.empty() ? metal::ticket{} : std::ranges::max(after);
        if (latest > state->submitted) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                std::format("{} waits for ticket {}, which was never issued", what, latest),
            });
        }

        @autoreleasepool {
            const auto order = std::scoped_lock{state->submitting};
            const auto begun = state->begin();
            if (!begun) {
                return begun;
            }

            const auto ticket = *begun;
            const auto before = std::max(latest, state->outside);
            id<MTLCommandBuffer> gate = nil;
            if (done(before)) {
                [recorded.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [recorded.encoder setComputePipelineState:state->finish];
                [recorded.encoder setBytes:&ticket length:sizeof(ticket) atIndex:0];
                [recorded.encoder setBuffer:state->finished offset:0 atIndex:1];
                [recorded.encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            } else {
                gate = [state->queue commandBuffer];
                [gate encodeWaitForEvent:state->event value:before];
                [gate commit];
            }
            [recorded.encoder endEncoding];
            recorded.encoder = nil;

            [recorded.buffer encodeSignalEvent:state->event value:ticket];
            [recorded.buffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
              if (buffer.status == MTLCommandBufferStatusCompleted && gate.error == nil) {
                  state->end(ticket, {});
                  return;
              }

              @autoreleasepool {
                  NSError* const problem = gate.error != nil ? gate.error : buffer.error;
                  const auto no_memory = problem.code == MTLCommandBufferErrorOutOfMemory;
                  const auto code =
                      no_memory ? metal::error_code::out_of_memory : metal::error_code::device_lost;
                  const auto gave_up =
                      gate.error != nil
                          ? std::format("the GPU gave up after some 5 s of waiting for ticket {}, work "
                                        "outside Metal such as the neural engine's: ",
                                        before)
                          : std::string{};
                  state->end(ticket, rei::error{code, std::format("{}, ticket {}, failed: {}{}", what, ticket,
                                                                  gave_up, detail::reason(problem))});
              }
            }];
            [recorded.buffer commit];
            state->submitted = ticket;

            return ticket;
        }
    }

    auto detail::submit(const metal::device& device,
                        const std::function<auto(const detail::outside_work& work)->void>& start)
        -> std::expected<metal::ticket, rei::error> {
        const auto state = device.m_state;
        const auto order = std::scoped_lock{state->submitting};
        const auto begun = state->begin();
        if (!begun) {
            return begun;
        }

        const auto ticket = *begun;
        state->submitted = ticket;
        state->outside = ticket;
        start({
            .event = (__bridge void*)state->event,
            .waits_for = ticket - 1,
            .signals = ticket,
            .ended = [state, ticket](std::optional<rei::error> failure) -> void {
                state->end(ticket, std::move(failure));
            },
        });

        return ticket;
    }

    auto device::wait(metal::ticket ticket, std::optional<std::chrono::nanoseconds> timeout) const
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        if (ticket > state.submitted) {
            return std::unexpected(rei::error{
                metal::error_code::invalid_argument,
                std::format("wait for ticket {}, which was never issued", ticket),
            });
        }

        const auto milliseconds =
            timeout ? static_cast<std::uint64_t>(std::max(
                          std::chrono::ceil<std::chrono::milliseconds>(*timeout).count(), std::int64_t{}))
                    : std::numeric_limits<std::uint64_t>::max();
        if (![state.event waitUntilSignaledValue:ticket timeoutMS:milliseconds]) {
            return std::unexpected(rei::error{
                metal::error_code::timed_out,
                std::format("ticket {} is not done after {} ms", ticket, milliseconds),
            });
        }

        auto lock = std::unique_lock{state.completing};
        const auto unproven = [&](metal::ticket other) -> bool {
            return other <= ticket && !state.ran_to_its_end(other);
        };
        state.completed.wait(lock, [&] -> bool { return std::ranges::none_of(state.running, unproven); });
        if (state.failure && state.failure->ticket <= ticket) {
            return std::unexpected(state.failure->error);
        }

        return {};
    }

    auto device::done(metal::ticket ticket) const noexcept -> bool {
        return m_state->event.signaledValue >= ticket;
    }

    auto device::handle() const noexcept -> void* {
        return (__bridge void*)m_state->device;
    }
} // namespace rei::gpu::metal
