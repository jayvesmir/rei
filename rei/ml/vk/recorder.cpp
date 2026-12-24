#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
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
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto idle_evaluations = std::uint64_t{4};
        constexpr auto groups_per_axis = std::uint64_t{65535};
    } // namespace

    auto limits_of(const gpu::vk::device& device) -> detail::buffer_limits {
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

        const auto largest = std::min(vulkan_11.maxMemoryAllocationSize, maintenance.maxBufferSize);
        const auto bound =
            std::min(largest, VkDeviceSize{properties.properties.limits.maxStorageBufferRange});

        return {
            .bound = bound / detail::memory_unit * detail::memory_unit,
            .allocated = largest / detail::memory_unit * detail::memory_unit,
        };
    }

    auto most_subgroups(const gpu::vk::device& device) -> std::uint32_t {
        auto vulkan_13 = VkPhysicalDeviceVulkan13Properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
        };
        auto properties = VkPhysicalDeviceProperties2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &vulkan_13,
        };
        device.instance().raw().vkGetPhysicalDeviceProperties2(device.physical().handle, &properties);

        return vulkan_13.maxComputeWorkgroupSubgroups;
    }

    auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error> {
        const auto bytes = detail::elements(extents) * ml::bits(dtype) / 8;
        if (bytes > most) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} takes {} bytes, and the device binds {} at most", dtype, extents, bytes,
                            most),
            });
        }

        return bytes;
    }

    struct buffer_pool::lease {
        std::weak_ptr<detail::buffer_pool> home;
        gpu::vk::buffer buffer;
        buffer_pool::shelf shelf;
        std::uint64_t needed_in;

        ~lease() {
            if (const auto owner = home.lock()) {
                owner->_take_back(*this);
            }
        }
    };

    buffer_pool::buffer_pool(gpu::vk::device device, std::string_view name,
                             std::optional<std::uint64_t> limit)
        : m_device(std::move(device)), m_name(name.empty() ? "array" : std::format("{} array", name)),
          m_block(detail::limits_of(m_device).allocated), m_limit(limit) {}

    auto buffer_pool::_lend(std::uint64_t size, buffer_pool::shelf shelf)
        -> std::expected<std::shared_ptr<buffer_pool::lease>, rei::error> {
        const auto is_workspace = shelf == buffer_pool::shelf::workspaces;
        const auto holds_numbers = shelf == buffer_pool::shelf::numbers;
        auto lock = std::unique_lock{m_mutex};

        auto& spares = m_spare[shelf];
        for (auto each = spares.lower_bound(size); each != spares.end(); each++) {
            auto& [held, spare] = *each;
            const auto is_half_empty = held > 2 * size;
            if (is_half_empty && !is_workspace) {
                break;
            }
            if ((holds_numbers && spare.submission > m_finished) ||
                (spare.held_until && !m_device.done(*spare.held_until))) {
                continue;
            }

            auto lease =
                std::make_shared<buffer_pool::lease>(weak_from_this(), std::move(spare.buffer), shelf,
                                                     is_half_empty ? spare.evaluation : m_evaluation);
            m_memory.spare -= held;
            m_memory.used += held;
            spares.erase(each);

            return lease;
        }
        if (is_workspace) {
            lock.unlock();
            trim();
            lock.lock();
        }

        const auto held = m_memory.used + m_memory.spare;
        if (m_limit && held + size > *m_limit) {
            return std::unexpected(rei::error{
                gpu::vk::error_code::out_of_memory,
                std::format("{} bytes more are needed, the engine holds {}, {} of them spare, and "
                            "engine_options::memory_limit is {}",
                            size, held, m_memory.spare, *m_limit),
            });
        }
        lock.unlock();

        auto buffer = gpu::vk::buffer::make(
            m_device, {
                          .size = size,
                          .usage = gpu::vk::buffer_usage::storage_buffer |
                                   gpu::vk::buffer_usage::transfer_dst | gpu::vk::buffer_usage::transfer_src,
                          .host = holds_numbers ? gpu::vk::host_access::write : gpu::vk::host_access::none,
                          .name = m_name,
                      });
        if (!buffer) {
            return std::unexpected(std::move(buffer).error());
        }

        lock.lock();
        m_memory.used += size;
        m_memory.peak = std::max(m_memory.peak, m_memory.used + m_memory.spare);

        return std::make_shared<buffer_pool::lease>(weak_from_this(), std::move(*buffer), shelf,
                                                    m_evaluation);
    }

    auto buffer_pool::_take_back(buffer_pool::lease& lease) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.extract(lease.buffer.handle());
        const auto size = lease.buffer.size();

        m_memory.used -= size;
        m_memory.spare += size;
        m_returned.push_back({
            .buffer = std::move(lease.buffer),
            .shelf = lease.shelf,
            .submission = m_submitted,
            .evaluation = lease.shelf == buffer_pool::shelf::workspaces ? lease.needed_in : m_evaluation,
            .held_until = held ? std::optional{held.mapped()} : std::nullopt,
        });
    }

    auto buffer_pool::lend(std::uint64_t size) -> std::expected<detail::shared_buffer, rei::error> {
        return _lend(detail::rounded_up(size, detail::memory_unit), buffer_pool::shelf::arrays)
            .transform([](const std::shared_ptr<buffer_pool::lease>& lease) -> detail::shared_buffer {
                return {lease, &lease->buffer};
            });
    }

    auto buffer_pool::lend(std::span<const std::byte> content)
        -> std::expected<detail::shared_buffer, rei::error> {
        const auto lease =
            _lend(detail::rounded_up(content.size(), detail::memory_unit), buffer_pool::shelf::numbers);
        if (!lease) {
            return std::unexpected(lease.error());
        }
        if (const auto written = (*lease)->buffer.write(content); !written) {
            return std::unexpected(written.error());
        }

        return detail::shared_buffer{*lease, &(*lease)->buffer};
    }

    auto buffer_pool::workspace(std::uint64_t size)
        -> std::expected<std::vector<detail::shared_buffer>, rei::error> {
        auto blocks = std::vector<detail::shared_buffer>{};
        for (auto begin = std::uint64_t{}; begin < size; begin += m_block) {
            const auto lease = _lend(std::min(size - begin, m_block), buffer_pool::shelf::workspaces);
            if (!lease) {
                return std::unexpected(lease.error());
            }
            blocks.emplace_back(*lease, &(*lease)->buffer);
        }

        return blocks;
    }

    auto buffer_pool::hold(const gpu::vk::buffer& buffer, gpu::vk::ticket until) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_held.insert_or_assign(buffer.handle(), until);
    }

    auto buffer_pool::next_evaluation() -> void {
        next_pass();
        const auto lock = std::scoped_lock{m_mutex};

        m_evaluation++;
        for (auto& spares : m_spare | std::views::values) {
            std::erase_if(spares, [&](const auto& each) -> bool {
                const auto& [size, spare] = each;
                const auto idle = m_evaluation - spare.evaluation > idle_evaluations;
                m_memory.spare -= idle ? size : 0;

                return idle;
            });
        }
    }

    auto buffer_pool::next_pass() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        for (auto& each : m_returned) {
            const auto size = each.buffer.size();
            auto& spares = m_spare[each.shelf];
            spares.emplace_hint(spares.lower_bound(size), size, std::move(each));
        }
        m_returned.clear();
    }

    auto buffer_pool::submitted(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_submitted = ticket.value;
    }

    auto buffer_pool::finished(gpu::vk::ticket ticket) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_finished = std::max(m_finished, ticket.value);
    }

    auto buffer_pool::block() const noexcept -> std::uint64_t {
        return m_block;
    }

    auto buffer_pool::is_held(const gpu::vk::buffer& buffer) const -> bool {
        const auto lock = std::scoped_lock{m_mutex};
        const auto held = m_held.find(buffer.handle());

        return held != m_held.end() && !m_device.done(held->second);
    }

    auto buffer_pool::memory() const -> ml::engine_memory {
        const auto lock = std::scoped_lock{m_mutex};
        return m_memory;
    }

    auto buffer_pool::trim() -> void {
        {
            const auto lock = std::scoped_lock{m_mutex};
            m_spare.clear();
            m_returned.clear();
            m_memory.spare = 0;
        }

        m_device.collect();
    }

    struct recorder::state {
        struct touched {
            std::uint64_t pass{};
            detail::byte_ranges read{};
            detail::byte_ranges written{};
        };

        struct operand {
            std::reference_wrapper<state::touched> buffer;
            detail::byte_range range;
        };

        struct open_pass {
            std::uint64_t number;
            gpu::vk::compute_pass pass;

            open_pass(std::uint64_t number, gpu::vk::commands& commands)
                : number(number), pass(commands.compute({.concurrent = true, .name = "kernels"})) {}
        };

        detail::resources& resources;
        std::string name;
        gpu::vk::commands commands;
        detail::hole_source holes;
        std::optional<state::open_pass> open{};
        std::uint64_t passes{};
        std::size_t dispatches{};
        std::unordered_map<VkBuffer, state::touched> buffers{};
        std::vector<state::operand> reads{};
        std::vector<state::operand> writes{};
        std::string key{};

        auto close() -> void {
            if (open) {
                open.reset();
                resources.pool->next_pass();
            }
        }

        [[nodiscard]] auto bind(const detail::tensor& tensor) const -> detail::binding {
            const auto& storage = tensor.storage;
            const auto width = std::uint64_t{ml::bits(tensor.dtype)} / 8;
            const auto unit = resources.device.limits().minStorageBufferOffsetAlignment;

            auto last = storage.offset;
            for (const auto [extent, stride] : std::views::zip(tensor.extents, storage.strides)) {
                last += (extent - 1) * stride;
            }

            const auto first = storage.offset * width;
            const auto start = (first / unit) * unit;
            const auto end = std::min(detail::rounded_up((last + 1) * width, 4), storage.buffer->size());

            return {
                .range = {*storage.buffer, start, end - start},
                .offset = static_cast<std::uint32_t>((first - start) / width),
            };
        }

        auto find(std::span<const detail::tensor> tensors, std::vector<state::operand>& operands) -> void {
            operands.clear();
            for (const auto& tensor : tensors) {
                const auto range = bind(tensor).range;
                operands.push_back({
                    .buffer = buffers[range.buffer.handle()],
                    .range = {.begin = range.offset, .end = range.offset + *range.size},
                });
            }
        }

        [[nodiscard]] auto meet(std::span<const state::operand> operands,
                                detail::byte_ranges state::touched::* ranges) const -> bool {
            return std::ranges::any_of(operands, [&](const state::operand& operand) -> bool {
                const auto& buffer = operand.buffer.get();
                return buffer.pass == open->number && (buffer.*ranges).meets(operand.range);
            });
        }

        auto remember(std::span<const state::operand> operands, detail::byte_ranges state::touched::* ranges)
            -> void {
            for (const auto& operand : operands) {
                auto& buffer = operand.buffer.get();
                if (std::exchange(buffer.pass, open->number) != open->number) {
                    buffer.read.clear();
                    buffer.written.clear();
                }
                (buffer.*ranges).add(operand.range);
            }
        }
    };

    recorder::recorder(detail::resources& resources, std::string_view name, detail::hole_source holes)
        : m_state(std::make_unique<recorder::state>(resources, std::string{name},
                                                    resources.queue.record(name), std::move(holes))) {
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
        auto& shaders = m_state->resources.shaders;
        if (const auto found = shaders.find(name); found != shaders.end()) {
            return found->second;
        }

        auto made = make();
        if (made) {
            shaders.emplace(name, *made);
        }

        return made;
    }

    auto recorder::key_of(std::string_view kernel, std::uint32_t variant,
                          std::span<const gpu::vk::specialization> constants,
                          std::optional<std::uint32_t> subgroup_size) -> const std::string& {
        auto& key = m_state->key;
        const auto add = [&](std::uint32_t word) -> void {
            const auto bytes = std::bit_cast<std::array<char, sizeof(word)>>(word);
            key.append(bytes.data(), bytes.size());
        };

        key.assign(kernel);
        key.push_back('\0');
        add(variant);
        for (const auto& constant : constants) {
            add(constant.id);
            add(constant.bits);
        }
        if (subgroup_size) {
            add(*subgroup_size);
        }

        return key;
    }

    auto recorder::_finished(const std::string& key) const -> std::optional<detail::known_pipeline> {
        const auto& pipelines = m_state->resources.pipelines;
        const auto found = pipelines.find(key);

        return found == pipelines.end() ? std::nullopt : std::optional<detail::known_pipeline>{found->second};
    }

    auto recorder::_finish(const std::string& key, const gpu::vk::compute_pipeline_options& options)
        -> std::expected<detail::known_pipeline, rei::error> {
        return gpu::vk::compute_pipeline::make(device(), options)
            .transform([&](gpu::vk::compute_pipeline made) -> detail::known_pipeline {
                return m_state->resources.pipelines.emplace(key, std::move(made)).first->second;
            });
    }

    auto recorder::scratch(ml::dtype dtype, detail::extents extents)
        -> std::expected<detail::tensor, rei::error> {
        const auto bytes = detail::bytes_of(dtype, extents, facts().largest_buffer);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }

        auto place = m_state->holes ? m_state->holes(*bytes) : std::nullopt;
        if (!place) {
            auto lent = m_state->resources.pool->lend(*bytes);
            if (!lent) {
                return std::unexpected(std::move(lent).error());
            }
            place = detail::hole{.buffer = std::move(*lent)};
        }

        return detail::tensor{
            .dtype = dtype,
            .extents = extents,
            .storage =
                {
                    .engine = m_state->resources.engine,
                    .buffer = std::move(place->buffer),
                    .offset = place->begin * 8 / ml::bits(dtype),
                    .strides = detail::dense_strides(extents),
                },
        };
    }

    auto recorder::ready(std::span<const detail::tensor> operands) -> void {
        if (!m_state->open) {
            return;
        }

        m_state->find(operands, m_state->reads);
        if (m_state->meet(m_state->reads, &state::touched::written)) {
            m_state->close();
        }
    }

    auto recorder::pass(std::span<const detail::tensor> reads, const detail::tensor& writes)
        -> gpu::vk::compute_pass& {
        return pass(reads, std::span{&writes, 1});
    }

    auto recorder::pass(std::span<const detail::tensor> reads, std::span<const detail::tensor> writes)
        -> gpu::vk::compute_pass& {
        auto& self = *m_state;

        self.find(reads, self.reads);
        self.find(writes, self.writes);
        if (self.open && (self.meet(self.reads, &state::touched::written) ||
                          self.meet(self.writes, &state::touched::written) ||
                          self.meet(self.writes, &state::touched::read))) {
            self.close();
        }
        if (!self.open) {
            self.passes++;
            self.open.emplace(self.passes, self.commands);
        }
        self.remember(self.reads, &state::touched::read);
        self.remember(self.writes, &state::touched::written);
        self.dispatches++;

        return self.open->pass;
    }

    auto recorder::commands() -> gpu::vk::commands& {
        m_state->close();
        return m_state->commands;
    }

    auto recorder::take_part() -> gpu::vk::commands {
        m_state->close();
        m_state->dispatches = 0;
        return std::exchange(m_state->commands, m_state->resources.queue.record(m_state->name));
    }

    auto recorder::dispatches() const noexcept -> std::size_t {
        return m_state->dispatches;
    }

    auto recorder::bind(const detail::tensor& tensor) const -> detail::binding {
        return m_state->bind(tensor);
    }

    auto is_in_place(const detail::tensor& source, const detail::tensor& result) -> bool {
        return source.storage.buffer == result.storage.buffer &&
               source.storage.offset == result.storage.offset && source.dtype == result.dtype;
    }

    auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t {
        auto product = std::uint64_t{1};
        for (const auto extent : extents) {
            product *= extent;
        }

        return product;
    }

    auto dense_strides(std::span<const std::uint64_t> extents) -> detail::extents {
        auto strides = detail::extents(extents.size());
        auto stride = std::uint64_t{1};
        for (auto axis = extents.size(); axis > 0; axis--) {
            strides[axis - 1] = stride;
            stride *= extents[axis - 1];
        }

        return strides;
    }

    auto words(std::span<const std::uint64_t> values) -> std::array<std::uint32_t, ml::detail::max_rank> {
        auto result = std::array<std::uint32_t, ml::detail::max_rank>{};
        std::ranges::transform(values, result.begin(), [](std::uint64_t value) -> std::uint32_t {
            return static_cast<std::uint32_t>(value);
        });

        return result;
    }

    auto strides_of(const detail::tensor& tensor) -> std::array<std::uint32_t, ml::detail::max_rank> {
        auto strides = tensor.storage.strides;
        for (auto i = 0uz; i < strides.size(); i++) {
            strides[i] = tensor.extents[i] == 1 ? 0 : strides[i];
        }

        return detail::words(strides);
    }

    auto rounded_to(ml::dtype dtype, double number) -> std::expected<double, rei::error> {
        if (number == 0) {
            return number;
        }

        const auto given =
            ml::tensor_view::make(ml::dtype::float64, {}, std::as_bytes(std::span{&number, 1}));

        return ml::convert(*given, dtype)
            .and_then([](const ml::tensor& rounded) -> std::expected<ml::tensor, rei::error> {
                return ml::convert(rounded.view(), ml::dtype::float64);
            })
            .transform([](const ml::tensor& wide) -> double { return wide.values<double>()->front(); });
    }

    auto merged(std::span<const detail::tensor> operands) -> detail::layout {
        const auto& extents = operands.front().extents;
        auto result = detail::layout{.strides = std::vector<detail::extents>(operands.size())};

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

    auto contiguous(const detail::tensor& tensor) -> bool {
        const auto layout = detail::merged({&tensor, 1});

        return layout.extents.size() == 1 &&
               (layout.strides.front().front() == 1 || layout.extents.front() == 1);
    }

    auto grid_of(std::uint64_t count, std::uint32_t local_size) -> detail::grid {
        const auto groups = detail::parts(count, local_size);
        const auto rows = detail::parts(groups, groups_per_axis);
        const auto columns = detail::parts(groups, rows);

        return {
            .row = static_cast<std::uint32_t>(columns * local_size),
            .groups = {static_cast<std::uint32_t>(columns), static_cast<std::uint32_t>(rows), 1},
        };
    }

    auto grid_over(const detail::facts& facts, std::uint64_t down, std::uint64_t across) -> detail::grid {
        if (across > facts.most_groups[0] || down > facts.most_groups[1]) {
            return detail::grid_of(down * across, 1);
        }

        const auto row = static_cast<std::uint32_t>(across);
        return {.row = row, .groups = {row, static_cast<std::uint32_t>(down), 1}};
    }

    auto offers(const detail::facts& facts, std::optional<std::span<const gpu::vk::feature>> needed) -> bool {
        return needed && std::ranges::all_of(*needed, [&](gpu::vk::feature feature) -> bool {
                   return std::ranges::contains(facts.features, feature);
               });
    }

    auto supports(const detail::facts& facts, ml::dtype dtype, vk::level level) -> bool {
        return detail::offers(facts, vk::features(dtype, level));
    }

    auto check_words(const detail::facts& facts, ml::dtype dtype) -> std::expected<void, rei::error> {
        const auto width = ml::bits(dtype);
        const auto whole = width == 8 ? ml::dtype::uint8 : ml::dtype::uint16;
        if (width <= 16 && !detail::supports(facts, whole, vk::level::storage)) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("the device does not read and write {} bits by themselves", width),
            });
        }

        return {};
    }

    auto arithmetic(const detail::facts& facts, ml::dtype dtype) -> std::expected<ml::path, rei::error> {
        const auto has_generic = dtype == ml::dtype::float16 || dtype == ml::dtype::bfloat16;

        if (detail::supports(facts, dtype, vk::level::storage) &&
            detail::supports(facts, dtype, vk::level::arithmetic)) {
            return ml::path::hardware;
        }
        if (has_generic && detail::supports(facts, ml::dtype::uint16, vk::level::storage)) {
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
