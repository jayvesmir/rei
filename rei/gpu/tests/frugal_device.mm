#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>

#include "rei/gpu/tests/frugal_device.hpp"

@interface rei_frugal_pipeline : NSObject {
    id m_target;
    NSUInteger m_threads;
}
@end

@implementation rei_frugal_pipeline
- (instancetype)initWithTarget:(id)target threads:(NSUInteger)threads {
    self = [super init];
    m_target = target;
    m_threads = threads;

    return self;
}

- (id)forwardingTargetForSelector:(SEL)selector {
    return m_target;
}

- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return m_threads;
}
@end

@interface rei_frugal_device : NSObject {
    id<MTLDevice> m_target;
    NSUInteger m_threads;
}
@end

@implementation rei_frugal_device
- (instancetype)initWithTarget:(id<MTLDevice>)target threads:(NSUInteger)threads {
    self = [super init];
    m_target = target;
    m_threads = threads;

    return self;
}

- (id)forwardingTargetForSelector:(SEL)selector {
    return m_target;
}

- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                    options:(MTLPipelineOption)options
                                 reflection:(MTLAutoreleasedComputePipelineReflection*)reflection
                                      error:(NSError**)error {
    id<MTLComputePipelineState> made = [m_target newComputePipelineStateWithDescriptor:descriptor
                                                                               options:options
                                                                            reflection:reflection
                                                                                 error:error];
    if (made == nil) {
        return nil;
    }

    const auto asked = descriptor.maxTotalThreadsPerThreadgroup;

    return [[rei_frugal_pipeline alloc] initWithTarget:made threads:asked == 0 ? m_threads : asked];
}
@end

namespace rei::gpu::tests {
    frugal_device::frugal_device(std::uint32_t threads_of_a_group_unless_asked) {
        @autoreleasepool {
            auto* const device = [[rei_frugal_device alloc] initWithTarget:MTLCreateSystemDefaultDevice()
                                                                   threads:threads_of_a_group_unless_asked];
            m_handle = {
                (__bridge_retained void*)device,
                [](void* held) -> void { CFRelease(held); },
            };
        }
    }

    auto frugal_device::handle() const noexcept -> void* {
        return m_handle.get();
    }
} // namespace rei::gpu::tests
