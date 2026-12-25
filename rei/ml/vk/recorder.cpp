#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/detail/dispatch.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto groups_per_axis = std::uint64_t{65535};
    } // namespace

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

        const detail::facts& facts;
        recorder::lender lend;
        recorder::runner run;
        recorder::waiter wait;
        bool is_open{false};
        std::uint64_t pass{};
        std::unordered_map<VkBuffer, state::touched> buffers{};
        std::vector<state::operand> reads{};
        std::vector<state::operand> writes{};

        auto close() -> void {
            if (std::exchange(is_open, false)) {
                wait();
            }
        }

        [[nodiscard]] auto bind(const detail::tensor& tensor) const -> detail::binding {
            const auto& storage = tensor.storage;
            const auto width = std::uint64_t{ml::bits(tensor.dtype)} / 8;
            const auto unit = facts.offset_alignment;

            auto last = storage.offset;
            for (const auto [extent, stride] : std::views::zip(tensor.extents, storage.strides)) {
                last += (extent - 1) * stride;
            }

            const auto first = storage.offset * width;
            const auto start = (first / unit) * unit;
            const auto end = std::min(detail::rounded_up((last + 1) * width, 4), storage.buffer->size());

            return {
                .range = {.memory = *storage.buffer, .offset = start, .size = end - start},
                .offset = static_cast<std::uint32_t>((first - start) / width),
            };
        }

        auto find(std::span<const detail::tensor> tensors, std::vector<state::operand>& operands) -> void {
            operands.clear();
            for (const auto& tensor : tensors) {
                const auto& [memory, offset, size] = bind(tensor).range;
                operands.push_back({
                    .buffer = buffers[memory.get().handle()],
                    .range = {.begin = offset, .end = offset + size},
                });
            }
        }

        [[nodiscard]] auto meet(std::span<const state::operand> operands,
                                detail::byte_ranges state::touched::* ranges) const -> bool {
            return std::ranges::any_of(operands, [&](const state::operand& operand) -> bool {
                const auto& buffer = operand.buffer.get();
                return buffer.pass == pass && (buffer.*ranges).meets(operand.range);
            });
        }

        auto remember(std::span<const state::operand> operands, detail::byte_ranges state::touched::* ranges)
            -> void {
            for (const auto& operand : operands) {
                auto& buffer = operand.buffer.get();
                if (std::exchange(buffer.pass, pass) != pass) {
                    buffer.read.clear();
                    buffer.written.clear();
                }
                (buffer.*ranges).add(operand.range);
            }
        }
    };

    recorder::recorder(const detail::facts& facts, recorder::lender lend, recorder::runner run,
                       recorder::waiter wait)
        : m_state(
              std::make_unique<recorder::state>(facts, std::move(lend), std::move(run), std::move(wait))) {}

    recorder::recorder(recorder&& other) noexcept = default;

    auto recorder::operator=(recorder&& other) noexcept -> recorder& = default;

    recorder::~recorder() = default;

    auto recorder::_run(const detail::dispatch& dispatch, std::span<const detail::tensor> reads,
                        std::span<const detail::tensor> writes) -> detail::recorded {
        touch(reads, writes);
        return m_state->run(dispatch);
    }

    auto recorder::facts() const noexcept -> const detail::facts& {
        return m_state->facts;
    }

    auto recorder::bind(const detail::tensor& tensor) const -> detail::binding {
        return m_state->bind(tensor);
    }

    auto recorder::scratch(ml::dtype dtype, detail::extents extents)
        -> std::expected<detail::tensor, rei::error> {
        return detail::bytes_of(dtype, extents, facts().largest_buffer)
            .and_then([&](std::uint64_t bytes) -> std::expected<detail::lent_memory, rei::error> {
                return m_state->lend(bytes);
            })
            .transform([&](detail::lent_memory lent) -> detail::tensor {
                return {
                    .dtype = dtype,
                    .extents = extents,
                    .storage =
                        {
                            .buffer = std::move(lent.memory),
                            .offset = lent.begin * 8 / ml::bits(dtype),
                            .strides = detail::dense_strides(extents),
                        },
                };
            });
    }

    auto recorder::ready(std::span<const detail::tensor> operands) -> void {
        auto& self = *m_state;
        if (!self.is_open) {
            return;
        }

        self.find(operands, self.reads);
        if (self.meet(self.reads, &state::touched::written)) {
            self.close();
        }
    }

    auto recorder::touch(std::span<const detail::tensor> reads, std::span<const detail::tensor> writes)
        -> void {
        auto& self = *m_state;

        self.find(reads, self.reads);
        self.find(writes, self.writes);
        if (self.is_open && (self.meet(self.reads, &state::touched::written) ||
                             self.meet(self.writes, &state::touched::written) ||
                             self.meet(self.writes, &state::touched::read))) {
            self.close();
        }
        if (!std::exchange(self.is_open, true)) {
            self.pass++;
        }
        self.remember(self.reads, &state::touched::read);
        self.remember(self.writes, &state::touched::written);
    }

    auto recorder::wait_for_writes() -> void {
        m_state->close();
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
