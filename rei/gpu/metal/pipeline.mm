#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/detail/state.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    compute_pipeline::state::~state() {
        @autoreleasepool {
            pipeline = nil;
        }
    }

    compute_pipeline::compute_pipeline(std::shared_ptr<const compute_pipeline::state> state) noexcept
        : m_state(std::move(state)) {}

    auto compute_pipeline::make(const metal::device& device, const metal::compute_pipeline_options& options)
        -> std::expected<metal::compute_pipeline, rei::error> {
        const auto what = detail::quoted(options.name, "compute pipeline");

        @autoreleasepool {
            NSString* const text = detail::utf8(options.text);
            auto is_utf8 = text != nil;
            auto* const macros = [NSMutableDictionary<NSString*, NSObject*> new];
            for (const auto& macro : options.macros) {
                NSString* const name = detail::utf8(macro.name);
                NSString* const value = detail::utf8(macro.value);
                is_utf8 = is_utf8 && name != nil && value != nil;
                if (is_utf8) {
                    macros[name] = value;
                }
            }
            if (!is_utf8) {
                return std::unexpected(rei::error{
                    metal::error_code::compile_failed,
                    std::format("{}: its text or one of its macros is not UTF-8", what),
                });
            }

            auto* const compiling = [MTLCompileOptions new];
            compiling.languageVersion = MTLLanguageVersion3_2;
            compiling.mathMode = MTLMathModeSafe;
            compiling.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            compiling.preprocessorMacros = macros;

            NSError* problem = nil;
            id<MTLLibrary> library = [device.m_state->device newLibraryWithSource:text
                                                                          options:compiling
                                                                            error:&problem];
            if (library == nil) {
                return std::unexpected(rei::error{
                    metal::error_code::compile_failed,
                    std::format("{}: {}", what, detail::reason(problem)),
                });
            }

            NSArray<NSString*>* const functions =
                [library.functionNames sortedArrayUsingSelector:@selector(compare:)];
            const auto listed = detail::string_of([functions componentsJoinedByString:@", "]);
            if (options.function.empty() && functions.count != 1) {
                return std::unexpected(rei::error{
                    metal::error_code::invalid_argument,
                    functions.count == 0 ? std::format("{}: the text has no kernel function", what)
                                         : std::format("{}: the text has {} functions ({}), name one", what,
                                                       functions.count, listed),
                });
            }

            NSString* const name =
                options.function.empty() ? functions.firstObject : detail::utf8(options.function);
            if (![functions containsObject:name]) {
                return std::unexpected(rei::error{
                    metal::error_code::invalid_argument,
                    std::format("{}: the text has no function '{}', it has {}", what, options.function,
                                listed),
                });
            }

            id<MTLFunction> function = [library newFunctionWithName:name];
            if (function.functionType != MTLFunctionTypeKernel ||
                function.functionConstantsDictionary.count > 0) {
                return std::unexpected(rei::error{
                    metal::error_code::invalid_argument,
                    std::format(
                        "{}: '{}' has to be a kernel, without function constants: macros take their place",
                        what, detail::string_of(name)),
                });
            }

            const auto [width, height, depth] = options.threads;
            const auto threads = std::uint64_t{width} * height * depth;
            const auto most_threads = std::uint64_t{device.m_state->device.maxThreadsPerThreadgroup.width};

            auto* const description = [MTLComputePipelineDescriptor new];
            description.computeFunction = function;
            description.label = detail::utf8(options.name);
            description.maxTotalThreadsPerThreadgroup = std::min(threads, most_threads);

            MTLComputePipelineReflection* reflection = nil;
            id<MTLComputePipelineState> made =
                [device.m_state->device newComputePipelineStateWithDescriptor:description
                                                                      options:MTLPipelineOptionBindingInfo |
                                                                              MTLPipelineOptionBufferTypeInfo
                                                                   reflection:&reflection
                                                                        error:&problem];
            if (made == nil) {
                return std::unexpected(rei::error{
                    metal::error_code::compile_failed,
                    std::format("{}: {}", what, detail::reason(problem)),
                });
            }

            if (threads == 0 || threads > made.maxTotalThreadsPerThreadgroup) {
                return std::unexpected(rei::error{
                    metal::error_code::invalid_argument,
                    std::format("{}: a group has {} x {} x {} threads, and it runs 1 to {}", what, width,
                                height, depth, made.maxTotalThreadsPerThreadgroup),
                });
            }

            auto bindings = std::vector<metal::shader_binding>{};
            for (id<MTLBinding> binding in reflection.bindings) {
                if (!binding.used) {
                    continue;
                }
                if (binding.type != MTLBindingTypeBuffer) {
                    return std::unexpected(rei::error{
                        metal::error_code::invalid_argument,
                        std::format("{}: its argument '{}' is not a buffer, and commands bind buffers only",
                                    what, detail::string_of(binding.name)),
                    });
                }

                const auto buffer = (id<MTLBufferBinding>)binding;
                bindings.push_back({
                    .index = static_cast<std::uint32_t>(buffer.index),
                    .size = buffer.bufferDataSize,
                    .alignment = buffer.bufferAlignment,
                    .writable = buffer.access != MTLBindingAccessReadOnly,
                    .name = detail::string_of(buffer.name),
                });
            }

            return metal::compute_pipeline{std::make_shared<const compute_pipeline::state>(
                made, MTLSizeMake(width, height, depth), std::move(bindings), options.name)};
        }
    }

    auto compute_pipeline::lanes() const noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(m_state->pipeline.threadExecutionWidth);
    }

    auto compute_pipeline::shared_memory() const noexcept -> std::uint64_t {
        return m_state->pipeline.staticThreadgroupMemoryLength;
    }

    auto compute_pipeline::bindings() const noexcept -> std::span<const metal::shader_binding> {
        return m_state->bindings;
    }

    auto compute_pipeline::handle() const noexcept -> void* {
        return (__bridge void*)m_state->pipeline;
    }
} // namespace rei::gpu::metal
