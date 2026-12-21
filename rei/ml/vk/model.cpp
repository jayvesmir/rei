#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/model.hpp"
#include "rei/ml/vk/tensor.hpp"

namespace rei::ml::vk {
    namespace {
        struct transfer {
            ml::tensor_view source;
            vk::tensor_view destination;
        };

        struct slot {
            std::reference_wrapper<const ml::model::entry> entry;
            ml::dtype dtype;
            std::size_t buffer;
            std::uint64_t offset;
            std::uint64_t size;
        };

        constexpr auto storage_usage = gpu::vk::buffer_usage::storage_buffer |
                                       gpu::vk::buffer_usage::transfer_dst |
                                       gpu::vk::buffer_usage::transfer_src;

        auto descriptor_range(std::uint64_t size) noexcept -> std::uint64_t {
            return std::max<std::uint64_t>(4, ((size + 3) / 4) * 4);
        }

        auto buffer_limit(const gpu::vk::device& device) -> std::uint64_t {
            auto maintenance = VkPhysicalDeviceMaintenance4Properties{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
            };
            auto vulkan_11 = VkPhysicalDeviceVulkan11Properties{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
                .pNext = &maintenance,
            };
            auto properties = VkPhysicalDeviceProperties2{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &vulkan_11,
            };
            device.instance().raw().vkGetPhysicalDeviceProperties2(device.physical().handle, &properties);

            return std::min({
                vulkan_11.maxMemoryAllocationSize,
                maintenance.maxBufferSize,
                VkDeviceSize{properties.properties.limits.maxStorageBufferRange},
            });
        }

        auto stage(const gpu::vk::device& device, std::span<const transfer> transfers,
                   std::uint64_t staging_size) -> std::expected<void, rei::error> {
            const auto queue = device.queue();
            auto remaining = std::uint64_t{};
            for (const auto& item : transfers) {
                remaining += item.destination.size();
            }

            auto recorded = std::optional<gpu::vk::commands>{};
            auto staged = std::uint64_t{};
            for (const auto& [source, destination] : transfers) {
                for (auto done = std::uint64_t{}; done < destination.size();) {
                    const auto length = std::min(destination.size() - done, staging_size - staged);
                    if (!recorded) {
                        recorded.emplace(queue.record("upload"));
                    }

                    if (destination.dtype() == source.dtype()) {
                        recorded->upload(destination.buffer(), source.bytes().subspan(done, length),
                                         destination.offset() + done);
                    } else {
                        const auto first = done / 4;
                        const auto count = ((done + length + 3) / 4) - first;
                        const auto narrowed =
                            ml::tensor_view::make(ml::dtype::float64, ml::shape{count},
                                                  source.bytes().subspan(first * 8, count * 8))
                                .and_then([](const ml::tensor_view& piece)
                                              -> std::expected<ml::tensor, rei::error> {
                                    return ml::convert(piece, ml::dtype::float32);
                                });
                        if (!narrowed) {
                            return std::unexpected(narrowed.error());
                        }

                        recorded->upload(destination.buffer(),
                                         narrowed->bytes().subspan(done - (first * 4), length),
                                         destination.offset() + done);
                    }

                    done += length;
                    staged += length;
                    remaining -= length;
                    if (staged == staging_size || remaining == 0) {
                        const auto waited =
                            queue.submit(std::move(*recorded))
                                .and_then([&](gpu::vk::ticket ticket) -> std::expected<void, rei::error> {
                                    return device.wait(ticket);
                                });
                        if (!waited) {
                            return std::unexpected(waited.error());
                        }

                        recorded.reset();
                        staged = 0;
                    }
                }
            }

            return {};
        }
    } // namespace

    auto tensor::make(const gpu::vk::device& device, const vk::tensor_options& options)
        -> std::expected<vk::tensor, rei::error> {
        const auto elements = options.shape.elements();
        const auto width = ml::bits(options.dtype);
        if (!elements || *elements > std::numeric_limits<std::uint64_t>::max() / width) {
            return std::unexpected(rei::error{
                ml::error_code::shape_mismatch,
                std::format("the bits of {} {} do not fit 64 bits", options.dtype, options.shape),
            });
        }

        const auto bits = *elements * width;
        if (bits % 8 != 0) {
            return std::unexpected(rei::error{
                ml::error_code::shape_mismatch,
                std::format("{} {} takes {} bits, which is not a whole number of bytes", options.dtype,
                            options.shape, bits),
            });
        }

        const auto range = descriptor_range(bits / 8);
        const auto limit = buffer_limit(device);
        if (range > limit) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} needs {} bytes and the device's limit for one buffer is {}", options.dtype,
                            options.shape, range, limit),
            });
        }

        auto buffer =
            gpu::vk::buffer::make(device, {.size = range, .usage = storage_usage, .name = options.name});
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        return vk::tensor{options.dtype, options.shape, std::move(*buffer)};
    }

    auto tensor_view::descriptor(std::uint32_t binding) const -> gpu::vk::descriptor {
        return {binding, m_buffer, m_offset, descriptor_range(m_size)};
    }

    auto model::_place(std::string name, ml::dtype dtype, ml::shape shape, std::size_t buffer,
                       std::uint64_t offset, std::uint64_t size) -> void {
        m_entries.push_back(model::entry{
            .name = std::move(name),
            .tensor = vk::tensor_view{dtype, std::move(shape), m_buffers[buffer], offset, size},
        });
    }

    auto model::entries() const noexcept -> std::span<const model::entry> {
        return m_entries;
    }

    auto model::find(std::string_view name) const noexcept
        -> std::optional<std::reference_wrapper<const vk::tensor_view>> {
        const auto found = std::ranges::lower_bound(m_entries, name, {}, &model::entry::name);
        if (found == m_entries.end() || found->name != name) {
            return std::nullopt;
        }

        return std::cref(found->tensor);
    }

    auto model::group(std::string_view prefix) const noexcept -> std::span<const model::entry> {
        const auto first = std::ranges::lower_bound(m_entries, prefix, {}, &model::entry::name);
        const auto last =
            std::ranges::partition_point(first, m_entries.end(), [prefix](const model::entry& entry) -> bool {
                return entry.name.starts_with(prefix);
            });

        return {first, last};
    }

    auto model::buffers() const noexcept -> std::span<const gpu::vk::buffer> {
        return m_buffers;
    }

    auto upload(const gpu::vk::device& device, const ml::model& source, const vk::upload_options& options)
        -> std::expected<vk::model, rei::error> {
        if (options.buffer_size == 0) {
            return std::unexpected(
                rei::error{ml::error_code::invalid_argument, "upload with a buffer_size of 0"});
        }
        if (options.staging_size == 0) {
            return std::unexpected(
                rei::error{ml::error_code::invalid_argument, "upload with a staging_size of 0"});
        }

        const auto unit = std::max<std::uint64_t>(device.limits().minStorageBufferOffsetAlignment, 8);
        const auto device_limit = buffer_limit(device);
        const auto limit = options.buffer_size ? std::min(*options.buffer_size, device_limit) : device_limit;

        auto slots = std::vector<slot>{};
        auto sizes = std::vector<std::uint64_t>{};
        for (const auto& entry : source.group(options.prefix)) {
            if (options.select && !options.select(entry.name)) {
                continue;
            }

            const auto narrowed = options.narrow_float64 && entry.tensor.dtype() == ml::dtype::float64;
            const auto dtype = narrowed ? ml::dtype::float32 : entry.tensor.dtype();
            const auto size = narrowed ? entry.tensor.elements() * 4 : entry.tensor.bytes().size();
            const auto range = descriptor_range(size);
            if (range > limit) {
                auto quoted = std::string{'"'};
                for (const auto letter : std::string_view{entry.name}.substr(0, 64)) {
                    const auto code = static_cast<std::uint8_t>(letter);
                    if (letter == '"' || letter == '\\') {
                        quoted += {'\\', letter};
                    } else if (code < 0x20 || code >= 0x7f) {
                        quoted += std::format("\\x{{{:02x}}}", code);
                    } else {
                        quoted += letter;
                    }
                }
                quoted += '"';

                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("tensor {} needs {} bytes and the limit for one buffer is {}", quoted, range,
                                limit),
                });
            }

            const auto end = sizes.empty() ? std::uint64_t{} : sizes.back();
            const auto aligned = ((end + unit - 1) / unit) * unit;
            const auto fits =
                !sizes.empty() && options.layout == vk::layout::packed && aligned + range <= limit;
            const auto offset = fits ? aligned : 0;
            if (!fits) {
                sizes.emplace_back();
            }

            sizes.back() = offset + range;
            slots.push_back({
                .entry = entry,
                .dtype = dtype,
                .buffer = sizes.size() - 1,
                .offset = offset,
                .size = size,
            });
        }

        auto made = vk::model{};
        made.m_buffers.reserve(sizes.size());
        for (auto index = 0uz; index < sizes.size(); index++) {
            auto buffer = gpu::vk::buffer::make(
                device,
                {
                    .size = sizes[index],
                    .usage = storage_usage,
                    .name = options.name.empty() ? std::string{} : std::format("{} {}", options.name, index),
                });
            if (!buffer) {
                return std::unexpected(std::move(buffer).error());
            }

            made.m_buffers.push_back(std::move(*buffer));
        }

        auto transfers = std::vector<transfer>{};
        transfers.reserve(slots.size());
        for (const auto& placed : slots) {
            const auto& entry = placed.entry.get();
            made._place(entry.name, placed.dtype, entry.tensor.shape(), placed.buffer, placed.offset,
                        placed.size);
            transfers.push_back({.source = entry.tensor, .destination = made.m_entries.back().tensor});
        }

        if (auto staged = stage(device, transfers, options.staging_size); !staged) {
            return std::unexpected(std::move(staged).error());
        }

        return made;
    }

    auto upload(const gpu::vk::device& device, const ml::tensor_view& source, std::string name)
        -> std::expected<vk::tensor, rei::error> {
        auto made = vk::tensor::make(
            device, {.dtype = source.dtype(), .shape = source.shape(), .name = std::move(name)});
        if (!made) {
            return made;
        }

        const auto transfers = std::array{transfer{.source = source, .destination = made->view()}};
        if (auto staged = stage(device, transfers, vk::upload_options{}.staging_size); !staged) {
            return std::unexpected(std::move(staged).error());
        }

        return made;
    }

    auto read(const gpu::vk::device& device, const vk::tensor_view& source)
        -> std::expected<ml::tensor, rei::error> {
        auto made = ml::tensor::make(source.dtype(), source.shape());
        if (!made || source.size() == 0) {
            return made;
        }

        const auto chunk = std::min(source.size(), vk::upload_options{}.staging_size);
        const auto readback = gpu::vk::buffer::make(device, {
                                                                .size = chunk,
                                                                .usage = gpu::vk::buffer_usage::transfer_dst,
                                                                .host = gpu::vk::host_access::read_write,
                                                                .name = "readback",
                                                            });
        if (!readback) {
            return std::unexpected(readback.error());
        }

        const auto queue = device.queue();
        for (auto done = std::uint64_t{}; done < source.size(); done += chunk) {
            const auto length = std::min(chunk, source.size() - done);
            auto commands = queue.record("read");
            commands.copy(source.buffer(), *readback,
                          {.source_offset = source.offset() + done, .destination_offset = 0, .size = length});

            const auto waited = queue.submit(std::move(commands))
                                    .and_then([&](gpu::vk::ticket ticket) -> std::expected<void, rei::error> {
                                        return device.wait(ticket);
                                    });
            if (!waited) {
                return std::unexpected(waited.error());
            }
            if (auto copied = readback->read(made->bytes().subspan(done, length)); !copied) {
                return std::unexpected(std::move(copied).error());
            }
        }

        return made;
    }

    auto copy(gpu::vk::commands& commands, const vk::tensor_view& source, const vk::tensor_view& destination)
        -> std::expected<void, rei::error> {
        if (source.dtype() != destination.dtype() || source.shape() != destination.shape()) {
            return std::unexpected(rei::error{
                ml::error_code::shape_mismatch,
                std::format("copy of {} {} into {} {}", source.dtype(), source.shape(), destination.dtype(),
                            destination.shape()),
            });
        }

        commands.copy(source.buffer(), destination.buffer(),
                      {
                          .source_offset = source.offset(),
                          .destination_offset = destination.offset(),
                          .size = source.size(),
                      });

        return {};
    }
} // namespace rei::ml::vk
