#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/pipeline.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/backend/gpu/custom.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/metal/device.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"

namespace rei::ml::backend::metal {
    namespace {
        constexpr auto most_buffers = 31uz;
        constexpr auto most_constants = 4096uz;

        struct shader {
            gpu::metal::compute_pipeline_options options;
            metal::buffer_table buffers;
        };

        auto written_in_metal(const ml::kernel& kernel, std::size_t arrays) -> metal::shader {
            const auto count = static_cast<std::uint32_t>(arrays);

            return {
                .options =
                    {
                        .text = std::get<std::string>(kernel.source),
                        .function = kernel.entry_point,
                        .threads = *kernel.threads,
                    },
                .buffers =
                    {
                        .arrays = {std::from_range, std::views::iota(0U, count)},
                        .pushed = count,
                    },
            };
        }

        auto translated(const gpu::metal::shader_compiler& compiler, const ml::kernel& kernel,
                        std::size_t arrays) -> std::expected<metal::shader, rei::error> {
            auto compiled = compiler.compile(std::get<std::string>(kernel.source), kernel.entry_point);
            if (!compiled) {
                return std::unexpected(std::move(compiled).error());
            }

            auto buffers = metal::buffer_table{
                .arrays = std::vector<std::optional<std::uint32_t>>(arrays),
                .pushed = compiled->push_constants,
            };
            for (const auto& [name, set, binding, buffer] : compiled->arrays) {
                if (set != 0 || binding >= arrays) {
                    return std::unexpected(rei::error{
                        ml::error_code::invalid_argument,
                        std::format("its shader uses set {} binding {} ('{}'), and its arrays are the "
                                    "bindings 0 to {} of set 0",
                                    set, binding, name, arrays - 1),
                    });
                }
                buffers.arrays[binding] = buffer;
            }

            return metal::shader{
                .options = {.text = std::move(compiled->text), .threads = compiled->threads},
                .buffers = std::move(buffers),
            };
        }

        auto misfit_of(const metal::pipeline& pipeline, std::size_t inputs, std::size_t constants)
            -> std::optional<std::string> {
            const auto& [arrays, pushed] = pipeline.buffers;
            const auto bindings = pipeline.native.bindings();
            for (const auto& [index, size, alignment, writable, name] : bindings) {
                if (index == pushed) {
                    if (size > constants) {
                        return std::format("its shader reads {} bytes of constants, and {} are given", size,
                                           constants);
                    }
                    continue;
                }

                const auto place =
                    static_cast<std::size_t>(std::ranges::find(arrays, index) - arrays.begin());
                if (place == arrays.size()) {
                    return std::format(
                        "its shader uses buffer {} ('{}'), and its arrays are the buffers 0 to "
                        "{}, its constants the next one",
                        index, name, arrays.size() - 1);
                }
                if (writable && place < inputs) {
                    return std::format("its shader may write input {} ('{}')", place, name);
                }
            }
            for (auto i = inputs; i < arrays.size(); i++) {
                const auto writes = [&](const gpu::metal::shader_binding& each) -> bool {
                    return each.index == arrays[i] && each.writable;
                };
                if (std::ranges::none_of(bindings, writes)) {
                    return std::format("its shader does not write output {}, array {}", i - inputs, i);
                }
            }

            return std::nullopt;
        }

        auto pipeline_of(const gpu::metal::device& device, const gpu::metal::shader_compiler& compiler,
                         const ml::kernel& kernel, std::size_t inputs, std::size_t outputs)
            -> metal::made_pipeline {
            const auto arrays = inputs + outputs;
            const auto constants = kernel.constants.size();
            if (arrays >= most_buffers || constants > most_constants) {
                return std::unexpected(rei::error{
                    ml::error_code::invalid_argument,
                    std::format("it has {} arrays and {} bytes of constants, and Metal takes {} and {}",
                                arrays, constants, most_buffers - 1, most_constants),
                });
            }

            auto shader = kernel.language == ml::shader_language::metal
                              ? written_in_metal(kernel, arrays)
                              : translated(compiler, kernel, arrays);
            if (!shader) {
                return std::unexpected(std::move(shader).error());
            }
            shader->options.name = kernel.name;

            auto native = gpu::metal::compute_pipeline::make(device, shader->options);
            if (!native) {
                return std::unexpected(std::move(native).error());
            }
            auto made = metal::pipeline{.native = std::move(*native), .buffers = std::move(shader->buffers)};
            if (auto misfit = misfit_of(made, inputs, constants)) {
                return std::unexpected(rei::error{ml::error_code::invalid_argument, std::move(*misfit)});
            }

            return made;
        }
    } // namespace

    auto record(metal::recording& recording, const nodes::kernel& node,
                std::span<const backend::tensor> inputs, std::span<const backend::tensor> results)
        -> backend::recorded {
        auto& target = recording.target();
        const auto& kernel = *node.kernel;

        return backend::record(
            recording.recorder(), node, inputs, results,
            [&](std::span<const backend::bound_memory> arrays) -> backend::recorded {
                auto& device = target.device();
                const auto key = std::format("own {} {} {} {} {} {} {} {}", inputs.size(), results.size(),
                                             kernel.constants.size(), std::to_underlying(kernel.language),
                                             kernel.threads.value_or(std::array<std::uint32_t, 3>{}),
                                             kernel.entry_point.size(), kernel.entry_point,
                                             std::get<std::string>(kernel.source));

                const auto& pipeline = device.pipeline(
                    key,
                    [native = device.native(), compiler = device.compiler(), kernel = node.kernel,
                     made = inputs.size(), outputs = results.size()] -> metal::made_pipeline {
                        return pipeline_of(native, compiler, *kernel, made, outputs);
                    });
                target.run(pipeline, arrays, kernel.constants, kernel.groups);

                return {};
            });
    }
} // namespace rei::ml::backend::metal
