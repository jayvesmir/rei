#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/entries.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/model.hpp"
#include "rei/ml/vk/tensor.hpp"

namespace rei::ml::vk::experimental {
    namespace {
        struct transfer {
            ml::tensor_view source;
            experimental::tensor_view destination;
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
            return std::max(backend::rounded_up(size, 4), std::uint64_t{4});
        }

        auto run(const gpu::vk::device& device, gpu::vk::commands commands)
            -> std::expected<void, rei::error> {
            return device.queue()
                .submit(std::move(commands))
                .and_then([&](gpu::vk::ticket ticket) -> std::expected<void, rei::error> {
                    return device.wait(ticket);
                });
        }

        auto record_piece(gpu::vk::commands& commands, const transfer& transfer, std::uint64_t begin,
                          std::uint64_t length) -> std::expected<void, rei::error> {
            const auto& [source, destination] = transfer;
            if (destination.dtype() == source.dtype()) {
                commands.upload(destination.buffer(), source.bytes().subspan(begin, length),
                                destination.offset() + begin);
                return {};
            }

            const auto first = begin / 4;
            const auto count = backend::parts(begin + length, 4) - first;
            return ml::tensor_view::make(ml::dtype::float64, ml::shape{count},
                                         source.bytes().subspan(first * 8, count * 8))
                .and_then([](const ml::tensor_view& piece) -> std::expected<ml::tensor, rei::error> {
                    return ml::convert(piece, ml::dtype::float32);
                })
                .transform([&](const ml::tensor& narrowed) -> void {
                    commands.upload(destination.buffer(),
                                    narrowed.bytes().subspan(begin - (first * 4), length),
                                    destination.offset() + begin);
                });
        }

        auto stage(const gpu::vk::device& device, std::span<const transfer> transfers,
                   std::uint64_t staging_size) -> std::expected<void, rei::error> {
            auto remaining = std::uint64_t{};
            for (const auto& each : transfers) {
                remaining += each.destination.size();
            }

            auto recorded = std::optional<gpu::vk::commands>{};
            auto staged = std::uint64_t{};
            for (const auto& each : transfers) {
                const auto size = each.destination.size();
                for (auto done = std::uint64_t{}; done < size;) {
                    const auto length = std::min(size - done, staging_size - staged);
                    if (!recorded) {
                        recorded.emplace(device.queue().record("upload"));
                    }
                    if (auto written = record_piece(*recorded, each, done, length); !written) {
                        return written;
                    }

                    done += length;
                    staged += length;
                    remaining -= length;
                    if (staged == staging_size || remaining == 0) {
                        if (auto ended = run(device, std::move(*recorded)); !ended) {
                            return ended;
                        }

                        recorded.reset();
                        staged = 0;
                    }
                }
            }

            return {};
        }

        struct placement {
            std::vector<slot> slots{};
            std::vector<std::uint64_t> sizes{};
        };

        auto escaped(std::string_view name) -> std::string {
            constexpr auto longest = 64uz;

            auto result = std::string{'"'};
            for (const auto letter : name.substr(0, longest)) {
                const auto code = static_cast<std::uint8_t>(letter);
                if (letter == '"' || letter == '\\') {
                    result += {'\\', letter};
                } else if (code < 0x20 || code >= 0x7f) {
                    result += std::format("\\x{{{:02x}}}", code);
                } else {
                    result += letter;
                }
            }
            result += '"';

            return result;
        }

        auto placed(const gpu::vk::device& device, const ml::model& source,
                    const experimental::upload_options& options) -> std::expected<placement, rei::error> {
            const auto unit = std::max<std::uint64_t>(device.limits().minStorageBufferOffsetAlignment, 8);
            const auto device_limit = backend::vk::limits_of(device).bound;
            const auto limit =
                options.buffer_size ? std::min(*options.buffer_size, device_limit) : device_limit;

            auto made = placement{};
            for (const auto& entry : source.group(options.prefix)) {
                if (options.select && !options.select(entry.name)) {
                    continue;
                }

                const auto narrowed = options.narrow_float64 && entry.tensor.dtype() == ml::dtype::float64;
                const auto dtype = narrowed ? ml::dtype::float32 : entry.tensor.dtype();
                const auto size = narrowed ? entry.tensor.elements() * 4 : entry.tensor.bytes().size();
                const auto range = descriptor_range(size);
                if (range > limit) {
                    const auto reason = limit < device_limit
                                            ? std::format("the limit for one buffer is {}", limit)
                                            : std::format("the device binds {} at most", limit);
                    return std::unexpected(rei::error{
                        ml::error_code::too_large,
                        std::format("tensor {} takes {} bytes, and {}", escaped(entry.name), range, reason),
                    });
                }

                auto& [slots, sizes] = made;
                const auto end = sizes.empty() ? std::uint64_t{} : sizes.back();
                const auto aligned = backend::rounded_up(end, unit);
                const auto fits = !sizes.empty() && options.layout == experimental::layout::packed &&
                                  aligned + range <= limit;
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

            return made;
        }
    } // namespace

    auto tensor::make(const gpu::vk::device& device, const experimental::tensor_options& options)
        -> std::expected<experimental::tensor, rei::error> {
        const auto size = ml::detail::byte_size(options.dtype, options.shape);
        if (!size) {
            return std::unexpected(size.error());
        }

        const auto range = descriptor_range(*size);
        const auto limit = backend::vk::limits_of(device).bound;
        if (range > limit) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} takes {} bytes, and the device binds {} at most", options.dtype,
                            options.shape, range, limit),
            });
        }

        auto buffer =
            gpu::vk::buffer::make(device, {.size = range, .usage = storage_usage, .name = options.name});
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        return experimental::tensor{options.dtype, options.shape, std::move(*buffer)};
    }

    auto tensor_view::descriptor(std::uint32_t binding) const -> gpu::vk::descriptor {
        return {binding, m_buffer, m_offset, descriptor_range(m_size)};
    }

    auto model::_place(std::string name, ml::dtype dtype, ml::shape shape, std::size_t buffer,
                       std::uint64_t offset, std::uint64_t size) -> void {
        m_entries.push_back(model::entry{
            .name = std::move(name),
            .tensor = experimental::tensor_view{dtype, std::move(shape), m_buffers[buffer], offset, size},
        });
    }

    auto model::entries() const noexcept -> std::span<const model::entry> {
        return m_entries;
    }

    auto model::find(std::string_view name) const noexcept
        -> std::optional<std::reference_wrapper<const experimental::tensor_view>> {
        return ml::detail::find_tensor(entries(), name);
    }

    auto model::group(std::string_view prefix) const noexcept -> std::span<const model::entry> {
        return ml::detail::group_of(entries(), prefix);
    }

    auto model::buffers() const noexcept -> std::span<const gpu::vk::buffer> {
        return m_buffers;
    }

    auto upload(const gpu::vk::device& device, const ml::model& source,
                const experimental::upload_options& options)
        -> std::expected<experimental::model, rei::error> {
        if (options.buffer_size == 0) {
            return std::unexpected(
                rei::error{ml::error_code::invalid_argument, "upload with a buffer_size of 0"});
        }
        if (options.staging_size == 0) {
            return std::unexpected(
                rei::error{ml::error_code::invalid_argument, "upload with a staging_size of 0"});
        }

        const auto placement = placed(device, source, options);
        if (!placement) {
            return std::unexpected(placement.error());
        }

        const auto& [slots, sizes] = *placement;
        auto made = experimental::model{};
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
        for (const auto& [placed, dtype, buffer, offset, size] : slots) {
            const auto& entry = placed.get();
            made._place(entry.name, dtype, entry.tensor.shape(), buffer, offset, size);
            transfers.push_back({.source = entry.tensor, .destination = made.m_entries.back().tensor});
        }

        if (auto staged = stage(device, transfers, options.staging_size); !staged) {
            return std::unexpected(std::move(staged).error());
        }

        return made;
    }

    auto upload(const gpu::vk::device& device, const ml::tensor_view& source, std::string name)
        -> std::expected<experimental::tensor, rei::error> {
        auto made = experimental::tensor::make(
            device, {.dtype = source.dtype(), .shape = source.shape(), .name = std::move(name)});
        if (!made) {
            return made;
        }

        const auto transfers = std::array{transfer{.source = source, .destination = made->view()}};
        if (auto staged = stage(device, transfers, experimental::upload_options{}.staging_size); !staged) {
            return std::unexpected(std::move(staged).error());
        }

        return made;
    }

    auto read(const gpu::vk::device& device, const experimental::tensor_view& source)
        -> std::expected<ml::tensor, rei::error> {
        auto made = ml::tensor::make(source.dtype(), source.shape());
        if (!made || source.size() == 0) {
            return made;
        }

        const auto chunk = std::min(source.size(), experimental::upload_options{}.staging_size);
        const auto readback = gpu::vk::buffer::make(device, {
                                                                .size = chunk,
                                                                .usage = gpu::vk::buffer_usage::transfer_dst,
                                                                .host = gpu::vk::host_access::read_write,
                                                                .name = "readback",
                                                            });
        if (!readback) {
            return std::unexpected(readback.error());
        }

        for (auto done = std::uint64_t{}; done < source.size(); done += chunk) {
            const auto length = std::min(chunk, source.size() - done);
            auto commands = device.queue().record("read");
            commands.copy(source.buffer(), *readback,
                          {.source_offset = source.offset() + done, .destination_offset = 0, .size = length});

            if (auto ended = run(device, std::move(commands)); !ended) {
                return std::unexpected(std::move(ended).error());
            }
            if (auto copied = readback->read(made->bytes().subspan(done, length)); !copied) {
                return std::unexpected(std::move(copied).error());
            }
        }

        return made;
    }

    auto copy(gpu::vk::commands& commands, const experimental::tensor_view& source,
              const experimental::tensor_view& destination) -> std::expected<void, rei::error> {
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
} // namespace rei::ml::vk::experimental
