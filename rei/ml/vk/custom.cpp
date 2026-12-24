#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto fewest_pushed_descriptors = 32U;

        auto misfit_of(const gpu::vk::device& device, const gpu::vk::shader& shader, std::size_t inputs,
                       std::size_t outputs) -> std::optional<std::string> {
            const auto& limits = device.limits();
            const auto most_arrays =
                std::min(fewest_pushed_descriptors, limits.maxPerStageDescriptorStorageBuffers);
            if (inputs + outputs > most_arrays) {
                return std::format("it has {} arrays, and the device takes {} at most", inputs + outputs,
                                   most_arrays);
            }

            const auto [width, height, depth] = shader.local_size();
            if (!std::ranges::equal(std::array{width, height, depth}, limits.maxComputeWorkGroupSize,
                                    std::ranges::less_equal{}) ||
                std::uint64_t{width} * height * depth > limits.maxComputeWorkGroupInvocations) {
                return std::format("its shader has {} x {} x {} threads in a work group, and the device runs "
                                   "{} at most, {} along the axes",
                                   width, height, depth, limits.maxComputeWorkGroupInvocations,
                                   std::span{limits.maxComputeWorkGroupSize});
            }

            if (shader.shared_memory() > limits.maxComputeSharedMemorySize) {
                return std::format("its shader shares {} bytes in a work group, and the device has {}",
                                   shader.shared_memory(), limits.maxComputeSharedMemorySize);
            }

            const auto bindings = shader.bindings();
            for (const auto& [set, binding, type, count, writable, name] : bindings) {
                if (set != 0 || binding >= inputs + outputs) {
                    return std::format("its shader uses set {} binding {} ('{}'), and its arrays are the "
                                       "bindings 0 to {} of set 0",
                                       set, binding, name, inputs + outputs - 1);
                }
                if (type != gpu::vk::descriptor_type::storage_buffer || count != 1) {
                    return std::format("binding {} ('{}') of its shader is not one storage buffer", binding,
                                       name);
                }
                if (writable && binding < inputs) {
                    return std::format("its shader may write input {} ('{}')", binding, name);
                }
            }
            for (auto i = inputs; i < inputs + outputs; i++) {
                const auto writes = [&](const gpu::vk::shader_binding& each) -> bool {
                    return each.binding == i && each.writable;
                };
                if (std::ranges::none_of(bindings, writes)) {
                    return std::format("its shader does not write output {}, binding {}", i - inputs, i);
                }
            }

            return std::nullopt;
        }

        auto pipeline_of(detail::recorder& recorder, const ml::kernel& kernel, std::size_t inputs,
                         std::size_t outputs) -> std::expected<gpu::vk::compute_pipeline, rei::error> {
            const auto source = std::visit(
                [](const auto& held) -> std::span<const std::byte> { return std::as_bytes(std::span{held}); },
                kernel.source);
            auto name = std::format("own {} {} {} {} {}", inputs, outputs, kernel.constants.size(),
                                    kernel.entry_point.size(), kernel.entry_point);
            name += std::string_view{reinterpret_cast<const char*>(source.data()), source.size()};

            return recorder.pipeline(
                name, [&] -> std::expected<gpu::vk::compute_pipeline_options, rei::error> {
                    auto shader = recorder.compiler().load(source, kernel.entry_point);
                    if (!shader) {
                        return std::unexpected(std::move(shader).error());
                    }
                    if (auto misfit = misfit_of(recorder.device(), *shader, inputs, outputs)) {
                        return std::unexpected(
                            rei::error{ml::error_code::invalid_argument, std::move(*misfit)});
                    }

                    auto bindings = std::views::iota(0U, static_cast<std::uint32_t>(inputs + outputs)) |
                                    std::views::transform([](std::uint32_t binding) -> gpu::vk::set_binding {
                                        return {
                                            .binding = binding,
                                            .type = gpu::vk::descriptor_type::storage_buffer,
                                            .stages = gpu::vk::shader_stage::compute,
                                        };
                                    }) |
                                    std::ranges::to<std::vector>();
                    auto set = gpu::vk::set_layout::make(recorder.device(),
                                                         {.bindings = std::move(bindings), .pushed = true});
                    if (!set) {
                        return std::unexpected(std::move(set).error());
                    }

                    return gpu::vk::compute_pipeline_options{
                        .shader = std::move(*shader),
                        .sets = {std::move(*set)},
                        .push_constant_size = static_cast<std::uint32_t>(kernel.constants.size()),
                        .name = kernel.name,
                    };
                });
        }
    } // namespace

    auto choose([[maybe_unused]] const detail::facts& facts, [[maybe_unused]] const nodes::kernel& node,
                [[maybe_unused]] const ml::array& array) -> detail::chosen {
        return detail::choice{};
    }

    auto record(detail::recorder& recorder, const nodes::kernel& node, std::span<const detail::tensor> inputs,
                std::span<const detail::tensor> results) -> detail::recorded {
        const auto& kernel = *node.kernel;
        const auto most_groups = std::span{recorder.device().limits().maxComputeWorkGroupCount};
        if (!std::ranges::equal(kernel.groups, most_groups, std::ranges::less_equal{})) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                std::format("it asks for {} work groups, and the device runs {} at most", kernel.groups,
                            most_groups),
            });
        }

        const auto pipeline = pipeline_of(recorder, kernel, inputs.size(), results.size());
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }

        auto packed = std::vector<detail::tensor>{};
        for (const auto& input : inputs) {
            const auto steps = detail::merged({&input, 1}).strides.front();
            const auto has_gaps =
                steps != std::vector{std::uint64_t{1}} && detail::elements(input.extents) != 1;
            if (!has_gaps && recorder.bind(input).offset == 0) {
                packed.push_back(input);
                continue;
            }

            auto copy = recorder.scratch(input.dtype, input.extents);
            if (!copy) {
                return std::unexpected(std::move(copy).error());
            }
            if (auto copied = detail::copy(recorder, input, *copy); !copied) {
                return copied;
            }
            packed.push_back(std::move(*copy));
        }
        for (const auto index : node.zeroed) {
            if (auto cleared = detail::clear(recorder, results[index]); !cleared) {
                return cleared;
            }
        }

        auto descriptors = std::vector<gpu::vk::descriptor>{};
        for (const auto arrays : {std::span<const detail::tensor>{packed}, results}) {
            for (const auto& array : arrays) {
                descriptors.emplace_back(static_cast<std::uint32_t>(descriptors.size()),
                                         recorder.bind(array).range);
            }
        }

        auto& pass = recorder.pass(packed, results);
        pass.bind(*pipeline);
        pass.push_descriptors(0, descriptors);
        if (!kernel.constants.empty()) {
            pass.push_constants(std::span<const std::byte>{kernel.constants});
        }
        pass.dispatch(kernel.groups[0], kernel.groups[1], kernel.groups[2]);

        return {};
    }
} // namespace rei::ml::vk::detail
