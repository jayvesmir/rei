#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceObjC.h>
#import <objc/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <sys/qos.h>
#include <unistd.h>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/detail/outside_work.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/ml/backend/neural/unit.hpp"

@protocol _ANEDeviceInfo
+ (BOOL)hasANE;
@end

@protocol _ANEInMemoryModelDescriptor
+ (id)modelWithMILText:(NSData*)text weights:(NSDictionary*)weights optionsPlist:(NSData*)options;
@end

@protocol _ANEInMemoryModel
+ (id)inMemoryModelWithDescriptor:(id)descriptor;
- (NSString*)hexStringIdentifier;
- (BOOL)compileWithQoS:(std::uint32_t)quality options:(NSDictionary*)options error:(NSError**)problem;
- (BOOL)loadWithQoS:(std::uint32_t)quality options:(NSDictionary*)options error:(NSError**)problem;
- (void)purgeCompiledModel;
- (BOOL)unloadWithQoS:(std::uint32_t)quality error:(NSError**)problem;
- (BOOL)evaluateWithQoS:(std::uint32_t)quality
                options:(NSDictionary*)options
                request:(id)request
                  error:(NSError**)problem;
- (void)unmapIOSurfacesWithRequest:(id)request;
@end

@protocol _ANEIOSurfaceObject
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end

@protocol _ANESharedWaitEvent
+ (id)waitEventWithValue:(std::uint64_t)value sharedEvent:(id)event;
@end

@protocol _ANESharedSignalEvent
+ (id)signalEventWithValue:(std::uint64_t)value
               symbolIndex:(std::uint32_t)symbol
                 eventType:(std::int64_t)type
               sharedEvent:(id)event;
@end

@protocol _ANESharedEvents
+ (id)sharedEventsWithSignalEvents:(NSArray*)signals waitEvents:(NSArray*)waits;
@end

@protocol _ANERequest
+ (id)requestWithInputs:(NSArray*)inputs
           inputIndices:(NSArray*)places_of_inputs
                outputs:(NSArray*)outputs
          outputIndices:(NSArray*)places_of_outputs
          weightsBuffer:(id)weights
              perfStats:(id)statistics
         procedureIndex:(NSNumber*)procedure
           sharedEvents:(id)events;
- (void)setCompletionHandler:(void (^)(BOOL is_done, NSError* problem))handler;
@end

@protocol rei_wrapped_event
- (id)baseObject;
@end

namespace rei::ml::backend::neural {
    namespace {
        constexpr auto framework =
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
        constexpr auto quality_of_service = static_cast<std::uint32_t>(QOS_CLASS_DEFAULT);

        auto operand_of(IOSurface* native) -> id {
            return [objc_getClass("_ANEIOSurfaceObject") objectWithIOSurface:(__bridge IOSurfaceRef)native];
        }

        auto request_of(NSArray* inputs, id result, id events) -> id<_ANERequest> {
            auto* const places = [NSMutableArray new];
            for (auto i = NSUInteger{}; i < inputs.count; i++) {
                [places addObject:[NSNumber numberWithUnsignedInteger:i]];
            }

            return [objc_getClass("_ANERequest") requestWithInputs:inputs
                                                      inputIndices:places
                                                           outputs:@[ result ]
                                                     outputIndices:@[ @0 ]
                                                     weightsBuffer:nil
                                                         perfStats:nil
                                                    procedureIndex:@0
                                                      sharedEvents:events];
        }

        struct mapped_surface {
            IOSurface* native;
            NSHashTable* models{[NSHashTable weakObjectsHashTable]};

            ~mapped_surface() {
                @autoreleasepool {
                    // a loaded model holds every surface it has run on until it is told to let go of it
                    for (id model in models) {
                        id operand = operand_of(native);
                        [model unmapIOSurfacesWithRequest:request_of(@[ operand ], operand, nil)];
                    }
                    models = nil;
                    native = nil;
                }
            }
        };

        auto reason_of(NSError* problem) -> std::string {
            const auto* const text = problem.localizedDescription.UTF8String;
            return text != nullptr ? text : "the framework gives no reason";
        }

        auto failure_of(NSError* problem) -> rei::error {
            return rei::error{
                gpu::metal::error_code::device_lost,
                std::format("the neural engine failed: {}", reason_of(problem)),
            };
        }

        auto missing_part() -> std::optional<std::string> {
            if (dlopen(framework, RTLD_NOW) == nullptr) {
                return std::format("{} can't be loaded", framework);
            }

            auto* const needed = @[
                @protocol(_ANEDeviceInfo),
                @protocol(_ANEInMemoryModelDescriptor),
                @protocol(_ANEInMemoryModel),
                @protocol(_ANEIOSurfaceObject),
                @protocol(_ANESharedWaitEvent),
                @protocol(_ANESharedSignalEvent),
                @protocol(_ANESharedEvents),
                @protocol(_ANERequest),
            ];
            for (Protocol* part in needed) {
                const auto* const name = protocol_getName(part);
                Class owner = objc_getClass(name);
                for (const auto is_of_the_class : {true, false}) {
                    auto count = 0U;
                    const auto methods = std::unique_ptr<objc_method_description, decltype(&std::free)>{
                        protocol_copyMethodDescriptionList(part, YES, !is_of_the_class, &count),
                        &std::free,
                    };
                    for (const auto& [method, types] : std::span{methods.get(), count}) {
                        auto* const found = is_of_the_class ? class_getClassMethod(owner, method)
                                                            : class_getInstanceMethod(owner, method);
                        const auto* const theirs = found != nullptr ? method_getTypeEncoding(found) : nullptr;
                        if (theirs == nullptr) {
                            return std::format("{} has no {}", name, sel_getName(method));
                        }
                        if (std::string_view{theirs} != types) {
                            return std::format("{} {} has the types {} and not {}", name, sel_getName(method),
                                               theirs, types);
                        }
                    }
                }
            }

            return [objc_getClass("_ANEDeviceInfo") hasANE] ? std::nullopt
                                                            : std::optional<std::string>{"this Mac has none"};
        }

        auto fault_of_a_product(const neural::unit& unit, const gpu::metal::device& device)
            -> std::optional<std::string> {
            constexpr auto side = 64uz;
            constexpr auto text = std::string_view{R"(
                func main<ios18>(tensor<fp16, [1, 1, 64, 64]> left, tensor<fp16, [1, 1, 64, 64]> right) {
                    bool turned = const()[name = string("turned"), val = bool(false)];
                    tensor<fp16, [1, 1, 64, 64]> product = matmul(transpose_x = turned, transpose_y = turned,
                                                                  x = left, y = right)[name = string("product")];
                } -> (product);
            )"};
            const auto program = neural::unit::compile(text, {});
            if (!program) {
                return program.error().detail();
            }

            const auto surfaces = std::array{
                neural::unit::make_surface(side * side * sizeof(_Float16)),
                neural::unit::make_surface(side * side * sizeof(_Float16)),
                neural::unit::make_surface(side * side * sizeof(_Float16)),
            };
            if (std::ranges::any_of(surfaces, std::logical_not{})) {
                return "there is no surface left";
            }

            const auto numbers_of = [](const neural::surface& surface) -> std::span<_Float16> {
                return {reinterpret_cast<_Float16*>(neural::unit::bytes_of(surface).data()), side * side};
            };
            const auto left = numbers_of(surfaces[0]);
            const auto right = numbers_of(surfaces[1]);
            const auto product = numbers_of(surfaces[2]);
            for (auto i = 0uz; i < side * side; i++) {
                left[i] = static_cast<_Float16>(static_cast<std::int32_t>(i * 7 % 5) - 2);
                right[i] = static_cast<_Float16>(static_cast<std::int32_t>(i * 11 % 7) - 3);
            }

            const auto ended =
                unit.submit(*program, {surfaces[0], surfaces[1]}, surfaces[2])
                    .and_then([&](gpu::metal::ticket ticket) -> std::expected<void, rei::error> {
                        return device.wait(ticket);
                    });
            if (!ended) {
                return ended.error().detail();
            }
            for (auto row = 0uz; row < side; row++) {
                for (auto column = 0uz; column < side; column++) {
                    auto sum = 0.0F;
                    for (auto inner = 0uz; inner < side; inner++) {
                        sum += static_cast<float>(left[(row * side) + inner]) *
                               static_cast<float>(right[(inner * side) + column]);
                    }
                    if (static_cast<float>(product[(row * side) + column]) != sum) {
                        return "it multiplies two small matrices wrong";
                    }
                }
            }

            return std::nullopt;
        }
    } // namespace

    class program {
      private:
        id m_model;

      public:
        explicit program(id model) noexcept : m_model(model) {}
        program(const program&) = delete;
        auto operator=(const program&) -> program& = delete;
        ~program() {
            @autoreleasepool {
                [m_model unloadWithQoS:quality_of_service error:nil];
                m_model = nil;
            }
        }

        [[nodiscard]] auto model() const noexcept -> id { return m_model; }
    };

    unit::unit(gpu::metal::device device) noexcept : m_device(std::move(device)) {}

    auto unit::open(const gpu::metal::device& device) -> std::expected<neural::unit, rei::error> {
        const auto refused = [](const std::string& reason) -> std::unexpected<rei::error> {
            return std::unexpected(rei::error{
                gpu::metal::error_code::no_suitable_device,
                std::format("the neural engine can't be used: {}", reason),
            });
        };

        @autoreleasepool {
            if (const auto missing = missing_part()) {
                return refused(*missing);
            }

            const auto own = gpu::metal::device::adopt(device.handle());
            if (!own) {
                return std::unexpected(own.error());
            }
            if (const auto fault = fault_of_a_product(neural::unit{*own}, *own)) {
                return refused(*fault);
            }

            return neural::unit{device};
        }
    }

    auto unit::make_surface(std::uint64_t bytes) -> neural::surface {
        @autoreleasepool {
            auto* const made = [[IOSurface alloc] initWithProperties:@{
                IOSurfacePropertyKeyWidth : [NSNumber numberWithUnsignedLongLong:bytes],
                IOSurfacePropertyKeyHeight : @1,
                IOSurfacePropertyKeyBytesPerElement : @1,
            }];
            if (made == nil) {
                return nullptr;
            }

            return std::make_shared<mapped_surface>(made);
        }
    }

    auto unit::bytes_of(const neural::surface& surface) -> std::span<std::byte> {
        auto* const held = (__bridge IOSurfaceRef) static_cast<const mapped_surface*>(surface.get())->native;
        return {static_cast<std::byte*>(IOSurfaceGetBaseAddress(held)), IOSurfaceGetAllocSize(held)};
    }

    auto unit::compile(std::string_view text, std::span<const std::byte> weights)
        -> std::expected<std::shared_ptr<const neural::program>, rei::error> {
        static auto compiled = std::atomic<std::uint64_t>{};
        @autoreleasepool {
            const auto whole =
                std::format("program(1.3)\n[buildInfo = dict<string, string>({{{{\"rei\", \"{}.{}\"}}}})]\n"
                            "{{\n{}}}\n",
                            getpid(), compiled++, text);
            auto* const program = [NSData dataWithBytes:whole.data() length:whole.size()];
            auto* const constants = [NSData dataWithBytes:weights.data() length:weights.size()];
            id descriptor = [objc_getClass("_ANEInMemoryModelDescriptor")
                modelWithMILText:program
                         weights:@{
                             @"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : constants}
                         }
                    optionsPlist:nil];
            id model = [objc_getClass("_ANEInMemoryModel") inMemoryModelWithDescriptor:descriptor];

            auto* const files = NSFileManager.defaultManager;
            auto* const folder =
                [NSTemporaryDirectory() stringByAppendingPathComponent:[model hexStringIdentifier]];
            [files createDirectoryAtPath:[folder stringByAppendingPathComponent:@"weights"]
                withIntermediateDirectories:YES
                                 attributes:nil
                                      error:nil];
            [program writeToFile:[folder stringByAppendingPathComponent:@"model.mil"] atomically:NO];
            [constants writeToFile:[folder stringByAppendingPathComponent:@"weights/weight.bin"]
                        atomically:NO];

            NSError* problem = nil;
            const auto is_loaded = [model compileWithQoS:quality_of_service options:@{} error:&problem] &&
                                   [model loadWithQoS:quality_of_service options:@{} error:&problem];
            [files removeItemAtPath:folder error:nil];
            [model purgeCompiledModel];
            if (!is_loaded) {
                return std::unexpected(rei::error{
                    gpu::metal::error_code::compile_failed,
                    std::format("the neural engine takes no such program: {}", reason_of(problem)),
                });
            }

            return std::make_shared<const neural::program>(model);
        }
    }

    auto unit::submit(std::shared_ptr<const neural::program> program, std::vector<neural::surface> inputs,
                      neural::surface result) const -> std::expected<gpu::metal::ticket, rei::error> {
        return gpu::metal::detail::submit(
            m_device, [&](const gpu::metal::detail::outside_work& work) -> void {
                @autoreleasepool {
                    const auto taken = [&](const neural::surface& surface) -> id {
                        const auto& [native, models] = *static_cast<const mapped_surface*>(surface.get());
                        [models addObject:program->model()];
                        return operand_of(native);
                    };
                    auto* const operands = [NSMutableArray new];
                    for (const auto& input : inputs) {
                        [operands addObject:taken(input)];
                    }

                    id event = (__bridge id)work.event;
                    // Metal's debug layer wraps the event, which the framework answers with an exception
                    if ([event respondsToSelector:@selector(baseObject)]) {
                        event = [event baseObject];
                    }
                    id wait = [objc_getClass("_ANESharedWaitEvent") waitEventWithValue:work.waits_for
                                                                           sharedEvent:event];
                    id signal = [objc_getClass("_ANESharedSignalEvent") signalEventWithValue:work.signals
                                                                                 symbolIndex:0
                                                                                   eventType:0
                                                                                 sharedEvent:event];
                    id events = [objc_getClass("_ANESharedEvents") sharedEventsWithSignalEvents:@[ signal ]
                                                                                     waitEvents:@[ wait ]];
                    auto request = request_of(operands, taken(result), events);
                    [request setCompletionHandler:[program, inputs, result, ended = work.ended](
                                                      BOOL is_done, NSError* problem) -> void {
                        ended(is_done ? std::nullopt : std::optional{failure_of(problem)});
                    }];

                    NSError* problem = nil;
                    if (![program->model() evaluateWithQoS:quality_of_service
                                                   options:@{}
                                                   request:request
                                                     error:&problem]) {
                        work.ended(failure_of(problem));
                    }
                }
            });
    }
} // namespace rei::ml::backend::neural
