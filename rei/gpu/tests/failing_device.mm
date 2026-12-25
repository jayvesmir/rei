#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <memory>
#include <utility>

#include "rei/gpu/tests/failing_device.hpp"

namespace rei::gpu::tests {
    struct planned_failure {
        std::uint32_t submissions_left;
        tests::last_signal signal;
        id<MTLCommandBuffer> buffer;
        MTLCommandBufferHandler handler;
    };
} // namespace rei::gpu::tests

using rei::gpu::tests::planned_failure;

@interface rei_forwarding : NSObject {
    id m_target;
    std::shared_ptr<planned_failure> m_failure;
}
@end

@implementation rei_forwarding
- (instancetype)initWithTarget:(id)target failure:(std::shared_ptr<planned_failure>)failure {
    self = [super init];
    m_target = target;
    m_failure = std::move(failure);

    return self;
}

- (id)forwardingTargetForSelector:(SEL)selector {
    return m_target;
}
@end

@interface rei_failing_buffer : rei_forwarding
@end

@implementation rei_failing_buffer {
    id<MTLSharedEvent> m_event;
    std::uint64_t m_value;
}

- (void)encodeSignalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    m_event = event;
    m_value = value;
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)handler {
    m_failure->handler = handler;
}

- (void)commit {
    m_failure->buffer = (id<MTLCommandBuffer>)self;
    if (m_failure->signal == rei::gpu::tests::last_signal::early) {
        m_event.signaledValue = m_value;
    }
}

- (MTLCommandBufferStatus)status {
    return MTLCommandBufferStatusError;
}

- (NSError*)error {
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:MTLCommandBufferErrorOutOfMemory
                           userInfo:@{NSLocalizedDescriptionKey : @"Insufficient Memory"}];
}
@end

@interface rei_failing_queue : rei_forwarding
@end

@implementation rei_failing_queue
- (id)commandBuffer {
    id<MTLCommandBuffer> buffer = [m_target commandBuffer];
    m_failure->submissions_left--;

    return m_failure->submissions_left == 0
               ? [[rei_failing_buffer alloc] initWithTarget:buffer failure:m_failure]
               : buffer;
}
@end

@interface rei_failing_device : rei_forwarding
@end

@implementation rei_failing_device
- (id)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)count {
    return [[rei_failing_queue alloc] initWithTarget:[m_target newCommandQueueWithMaxCommandBufferCount:count]
                                             failure:m_failure];
}
@end

namespace rei::gpu::tests {
    failing_device::failing_device(std::uint32_t failing_submission, tests::last_signal signal)
        : m_failure(std::make_shared<planned_failure>(failing_submission, signal)) {
        @autoreleasepool {
            auto* const device = [[rei_failing_device alloc] initWithTarget:MTLCreateSystemDefaultDevice()
                                                                    failure:m_failure];
            m_handle = {
                (__bridge_retained void*)device,
                [](void* held) -> void { CFRelease(held); },
            };
        }
    }

    auto failing_device::fail() const -> void {
        const auto handler = std::exchange(m_failure->handler, nil);
        handler(std::exchange(m_failure->buffer, nil));
    }

    auto failing_device::handle() const noexcept -> void* {
        return m_handle.get();
    }
} // namespace rei::gpu::tests
