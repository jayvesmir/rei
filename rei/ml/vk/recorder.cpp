#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto size_unit = std::uint64_t{256};
        constexpr auto idle_evaluations = std::uint64_t{4};
        constexpr auto groups_per_axis = std::uint64_t{65535};

        auto rounded_up(std::uint64_t value, std::uint64_t unit) noexcept -> std::uint64_t {
            return ((value + unit - 1) / unit) * unit;
        }

        template <typename ValueType, typename MakeType>
        auto made_once(std::map<std::string, ValueType>& known, const std::string& name, const MakeType& make)
            -> std::expected<ValueType, rei::error> {
            if (const auto found = known.find(name); found != known.end()) {
                return found->second;
            }

            auto made = make();
            if (made) {
                known.emplace(name, *made);
            }

            return made;
        }
    } // namespace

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

    struct pool::lease {
        std::weak_ptr<detail::pool> home;
        gpu::vk::buffer buffer;
        gpu::vk::host_access host;

        ~lease() {
            if (const auto owner = home.lock()) {
                owner->_take_back(std::move(buffer), host);
            }
        }
    };

    pool::pool(gpu::vk::device device, std::string_view name)
        : m_device(std::move(device)), m_name(name.empty() ? "array" : std::format("{} array", name)),
          m_limit((detail::buffer_limit(m_device) / size_unit) * size_unit) {}

    auto pool::_lend(std::uint64_t size, gpu::vk::host_access host)
        -> std::expected<std::shared_ptr<pool::lease>, rei::error> {
        auto lock = std::unique_lock{m_mutex};

        auto best = std::optional<std::size_t>{};
        for (auto i = 0uz; i < m_spare.size(); i++) {
            const auto& spare = m_spare[i];
            const auto held = spare.buffer.size();
            const auto free =
                host == gpu::vk::host_access::none ? spare.pass < m_pass : spare.submission <= m_finished;

            if (spare.host == host && free && held >= size && held <= 2 * size &&
                (!best || held <= m_spare[*best].buffer.size()) &&
                (!spare.held_until || m_device.done(*spare.held_until))) {
                best = i;
            }
        }

        if (best) {
            auto buffer = std::move(m_spare[*best].buffer);
            m_spare.erase(m_spare.begin() + static_cast<std::ptrdiff_t>(*best));
            m_memory.spare -= buffer.size();
            m_memory.used += buffer.size();

            return std::make_shared<pool::lease>(weak_from_this(), std::move(buffer), host);
        }
        lock.unlock();

        auto buffer = gpu::vk::buffer::make(m_device, {
                                                          .size = size,
                                                          .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                   gpu::vk::buffer_usage::transfer_dst |
                                                                   gpu::vk::buffer_usage::transfer_src,
                                                          .host = host,
                                                          .name = m_name,
                                                      });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        lock.lock();
        m_memory.used += size;
        m_memory.peak = std::max(m_memory.peak, m_memory.used + m_memory.spare);

        return std::make_shared<pool::lease>(weak_from_this(), std::move(*buffer), host);
    }

    auto pool::_take_back(gpu::vk::buffer buffer, gpu::vk::host_access host) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.extract(buffer.handle());

        m_memory.used -= buffer.size();
        m_memory.spare += buffer.size();
        m_spare.push_back({
            .buffer = std::move(buffer),
            .host = host,
            .pass = m_pass,
            .submission = m_submitted,
            .evaluation = m_evaluation,
            .held_until = held ? std::optional{held.mapped()} : std::nullopt,
        });
    }

    auto pool::lend(std::uint64_t size) -> std::expected<detail::shared_buffer, rei::error> {
        return _lend(rounded_up(size, size_unit), gpu::vk::host_access::none)
            .transform([](const std::shared_ptr<pool::lease>& lease) -> detail::shared_buffer {
                return {lease, &lease->buffer};
            });
    }

    auto pool::lend(std::span<const std::byte> content) -> std::expected<detail::shared_buffer, rei::error> {
        const auto lease = _lend(rounded_up(content.size(), size_unit), gpu::vk::host_access::write);
        if (!lease) {
            return std::unexpected(lease.error());
        }
        if (const auto written = (*lease)->buffer.write(content); !written) {
            return std::unexpected(written.error());
        }

        return detail::shared_buffer{*lease, &(*lease)->buffer};
    }

    auto pool::hold(const gpu::vk::buffer& buffer, gpu::vk::ticket until) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_held.insert_or_assign(buffer.handle(), until);
    }

    auto pool::next_evaluation() -> void {
        const auto lock = std::scoped_lock{m_mutex};

        m_evaluation++;
        std::erase_if(m_spare, [&](const pool::spare_buffer& spare) -> bool {
            const auto idle = m_evaluation - spare.evaluation > idle_evaluations;
            m_memory.spare -= idle ? spare.buffer.size() : 0;

            return idle;
        });
    }

    auto pool::next_pass() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_pass++;
    }

    auto pool::submitted(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_submitted = ticket.value;
    }

    auto pool::finished(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_finished = std::max(m_finished, ticket.value);
    }

    auto pool::size_of(ml::dtype dtype, const ml::shape& shape) const
        -> std::expected<std::uint64_t, rei::error> {
        const auto size = *shape.elements() * ml::bits(dtype) / 8;
        if (size > m_limit) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} takes {} bytes, and the device binds {} at most", dtype, shape, size,
                            m_limit),
            });
        }

        return size;
    }

    auto pool::memory() const -> ml::engine_memory {
        const auto lock = std::scoped_lock{m_mutex};
        return m_memory;
    }

    auto pool::trim() -> void {
        {
            const auto lock = std::scoped_lock{m_mutex};
            m_spare.clear();
            m_memory.spare = 0;
        }

        m_device.collect();
    }

    struct recorder::state {
        struct written {
            std::uint64_t begin;
            std::uint64_t end;
        };

        struct open_pass {
            gpu::vk::compute_pass pass;
            std::unordered_multimap<VkBuffer, state::written> writes{};

            explicit open_pass(gpu::vk::commands& commands)
                : pass(commands.compute({.concurrent = true, .name = "kernels"})) {}
        };

        detail::resources& resources;
        gpu::vk::commands commands;
        std::optional<state::open_pass> open{};

        auto close() -> void {
            if (open) {
                open.reset();
                resources.pool->next_pass();
            }
        }
    };

    recorder::recorder(detail::resources& resources, std::string_view name)
        : m_state(std::make_unique<recorder::state>(resources, resources.queue.record(name))) {
        resources.pool->next_pass();
    }

    recorder::~recorder() = default;

    auto recorder::device() const noexcept -> const gpu::vk::device& {
        return m_state->resources.device;
    }

    auto recorder::facts() const noexcept -> const detail::facts& {
        return m_state->resources.facts;
    }

    auto recorder::compiler() const noexcept -> const gpu::vk::shader_compiler& {
        return m_state->resources.compiler;
    }

    auto recorder::shader(const std::string& name, const detail::shader_source& make)
        -> std::expected<gpu::vk::shader, rei::error> {
        return made_once(m_state->resources.shaders, name, make);
    }

    auto recorder::pipeline(const std::string& name, const detail::pipeline_source& make)
        -> std::expected<gpu::vk::compute_pipeline, rei::error> {
        return made_once(
            m_state->resources.pipelines, name, [&] -> std::expected<gpu::vk::compute_pipeline, rei::error> {
                return make().and_then([&](const gpu::vk::compute_pipeline_options& options)
                                           -> std::expected<gpu::vk::compute_pipeline, rei::error> {
                    return gpu::vk::compute_pipeline::make(device(), options);
                });
            });
    }

    auto recorder::scratch(ml::dtype dtype, std::vector<std::uint64_t> extents)
        -> std::expected<detail::tensor, rei::error> {
        const auto shape = ml::shape{extents};
        auto& pool = *m_state->resources.pool;

        auto buffer =
            pool.size_of(dtype, shape)
                .and_then([&](std::uint64_t size) -> std::expected<detail::shared_buffer, rei::error> {
                    return pool.lend(size);
                });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        return detail::tensor{
            .dtype = dtype,
            .extents = std::move(extents),
            .storage =
                {
                    .engine = m_state->resources.engine,
                    .buffer = std::move(*buffer),
                    .strides = *shape.strides(),
                },
        };
    }

    auto recorder::ready(std::span<const detail::tensor> operands) -> void {
        const auto& open = m_state->open;
        if (open && std::ranges::any_of(operands, [&](const detail::tensor& operand) -> bool {
                const auto range = bind(operand).range;
                const auto [first, last] = open->writes.equal_range(range.buffer.handle());

                return std::any_of(first, last, [&](const auto& write) -> bool {
                    return range.offset < write.second.end && write.second.begin < range.offset + *range.size;
                });
            })) {
            m_state->close();
        }
    }

    auto recorder::pass(std::span<const detail::tensor> reads, const detail::tensor& writes)
        -> gpu::vk::compute_pass& {
        return pass(reads, std::span{&writes, 1});
    }

    auto recorder::pass(std::span<const detail::tensor> reads, std::span<const detail::tensor> writes)
        -> gpu::vk::compute_pass& {
        auto& open = m_state->open;

        ready(reads);
        ready(writes);
        if (!open) {
            open.emplace(m_state->commands);
        }
        for (const auto& written : writes) {
            const auto range = bind(written).range;
            open->writes.emplace(range.buffer.handle(),
                                 state::written{.begin = range.offset, .end = range.offset + *range.size});
        }

        return open->pass;
    }

    auto recorder::commands() -> gpu::vk::commands& {
        m_state->close();
        return m_state->commands;
    }

    auto recorder::bind(const detail::tensor& tensor) const -> detail::binding {
        const auto& storage = tensor.storage;
        const auto width = std::uint64_t{ml::bits(tensor.dtype)} / 8;
        const auto unit = device().limits().minStorageBufferOffsetAlignment;

        auto last = storage.offset;
        for (const auto [extent, stride] : std::views::zip(tensor.extents, storage.strides)) {
            last += (extent - 1) * stride;
        }

        const auto first = storage.offset * width;
        const auto start = (first / unit) * unit;
        const auto end = std::min(rounded_up((last + 1) * width, 4), storage.buffer->size());

        return {
            .range = {*storage.buffer, start, end - start},
            .offset = static_cast<std::uint32_t>((first - start) / width),
        };
    }

    auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t {
        auto product = std::uint64_t{1};
        for (const auto extent : extents) {
            product *= extent;
        }

        return product;
    }

    auto words(std::span<const std::uint64_t> values) -> std::array<std::uint32_t, detail::max_axes> {
        auto result = std::array<std::uint32_t, detail::max_axes>{};
        std::ranges::transform(values, result.begin(), [](std::uint64_t value) -> std::uint32_t {
            return static_cast<std::uint32_t>(value);
        });

        return result;
    }

    auto steps_of(const detail::tensor& tensor) -> std::array<std::uint32_t, detail::max_axes> {
        auto strides = tensor.storage.strides;
        for (auto i = 0uz; i < strides.size(); i++) {
            strides[i] = tensor.extents[i] == 1 ? 0 : strides[i];
        }

        return detail::words(strides);
    }

    auto merged(std::span<const detail::tensor> operands) -> detail::layout {
        const auto& extents = operands.front().extents;
        auto result = detail::layout{.strides = std::vector<std::vector<std::uint64_t>>(operands.size())};

        for (auto axis = 0uz; axis < extents.size(); axis++) {
            if (extents[axis] == 1) {
                continue;
            }

            auto adjacent = !result.extents.empty();
            for (auto i = 0uz; adjacent && i < operands.size(); i++) {
                const auto stride = operands[i].storage.strides[axis];
                adjacent = result.strides[i].back() == stride * extents[axis];
            }

            if (adjacent) {
                result.extents.back() *= extents[axis];
            } else {
                result.extents.push_back(extents[axis]);
            }
            for (const auto [operand, strides] : std::views::zip(operands, result.strides)) {
                if (adjacent) {
                    strides.pop_back();
                }
                strides.push_back(operand.storage.strides[axis]);
            }
        }

        if (result.extents.empty()) {
            result.extents.push_back(1);
            for (auto& strides : result.strides) {
                strides.push_back(0);
            }
        }

        return result;
    }

    auto grid_of(std::uint64_t count, std::uint32_t local_size) -> detail::grid {
        const auto groups = (count + local_size - 1) / local_size;
        const auto rows = (groups + groups_per_axis - 1) / groups_per_axis;
        const auto columns = (groups + rows - 1) / rows;

        return {
            .row = static_cast<std::uint32_t>(columns * local_size),
            .groups = {static_cast<std::uint32_t>(columns), static_cast<std::uint32_t>(rows), 1},
        };
    }

    auto supports(const detail::facts& facts, ml::dtype dtype, vk::level level) -> bool {
        const auto needed = vk::features(dtype, level);

        return needed && std::ranges::all_of(*needed, [&](gpu::vk::feature feature) -> bool {
                   return std::ranges::contains(facts.features, feature);
               });
    }

    auto arithmetic(const detail::facts& facts, ml::dtype dtype) -> std::expected<ml::path, rei::error> {
        const auto has_generic = dtype == ml::dtype::float16 || dtype == ml::dtype::bfloat16;

        if (supports(facts, dtype, vk::level::storage) && supports(facts, dtype, vk::level::arithmetic)) {
            return ml::path::hardware;
        }
        if (has_generic && supports(facts, ml::dtype::uint16, vk::level::storage)) {
            return ml::path::generic;
        }
        if (dtype == ml::dtype::float64 && facts.narrow_float64) {
            return ml::path::converted;
        }

        return std::unexpected(rei::error{
            ml::error_code::no_kernel,
            dtype == ml::dtype::float64
                ? "the device does not compute in float64, and engine_options::narrow_float64 is off"
                : std::format("the device does not compute in {}", dtype),
        });
    }
} // namespace rei::ml::vk::detail
