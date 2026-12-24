#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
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
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk {
    struct engine_options;
} // namespace rei::ml::vk

namespace rei::ml::vk::detail {
    struct layout {
        detail::extents extents{};
        std::vector<detail::extents> strides{};
    };

    struct binding {
        gpu::vk::buffer_range range;
        std::uint32_t offset;
    };

    struct grid {
        std::uint32_t row;
        std::array<std::uint32_t, 3> groups;
    };

    [[nodiscard]] constexpr auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
        return (whole + part - 1) / part;
    }

    using shader_source = std::function<auto()->std::expected<gpu::vk::shader, rei::error>>;
    using known_pipeline = std::reference_wrapper<const gpu::vk::compute_pipeline>;

    using shared_buffer = std::shared_ptr<const gpu::vk::buffer>;

    struct hole {
        detail::shared_buffer buffer;
        std::uint64_t begin{};
    };

    using hole_source = std::function<auto(std::uint64_t size)->std::optional<detail::hole>>;

    class buffer_pool : public std::enable_shared_from_this<detail::buffer_pool> {
      private:
        enum class shelf : std::uint8_t { arrays, numbers, workspaces };

        struct lease;

        struct spare_buffer {
            gpu::vk::buffer buffer;
            buffer_pool::shelf shelf;
            std::uint64_t submission;
            std::uint64_t evaluation;
            std::optional<gpu::vk::ticket> held_until;
        };

        using sized_buffers = std::multimap<std::uint64_t, buffer_pool::spare_buffer>;

        gpu::vk::device m_device;
        std::string m_name;
        std::uint64_t m_block;
        std::optional<std::uint64_t> m_limit;

        mutable std::mutex m_mutex{};
        std::map<buffer_pool::shelf, buffer_pool::sized_buffers> m_spare{};
        std::vector<buffer_pool::spare_buffer> m_returned{};
        std::unordered_map<VkBuffer, gpu::vk::ticket> m_held{};
        ml::engine_memory m_memory{};
        std::uint64_t m_evaluation{};
        std::uint64_t m_submitted{};
        std::uint64_t m_finished{};

        auto _lend(std::uint64_t size, buffer_pool::shelf shelf)
            -> std::expected<std::shared_ptr<buffer_pool::lease>, rei::error>;
        auto _take_back(buffer_pool::lease& lease) -> void;

      public:
        buffer_pool(gpu::vk::device device, std::string_view name, std::optional<std::uint64_t> limit);

        auto lend(std::uint64_t size) -> std::expected<detail::shared_buffer, rei::error>;
        auto lend(std::span<const std::byte> content) -> std::expected<detail::shared_buffer, rei::error>;
        auto workspace(std::uint64_t size) -> std::expected<std::vector<detail::shared_buffer>, rei::error>;
        auto hold(const gpu::vk::buffer& buffer, gpu::vk::ticket until) -> void;

        auto next_evaluation() -> void;
        auto next_pass() -> void;
        auto submitted(gpu::vk::ticket ticket) -> void;
        auto finished(gpu::vk::ticket ticket) -> void;

        [[nodiscard]] auto block() const noexcept -> std::uint64_t;
        [[nodiscard]] auto is_held(const gpu::vk::buffer& buffer) const -> bool;
        [[nodiscard]] auto memory() const -> ml::engine_memory;
        auto trim() -> void;
    };

    struct resources {
        gpu::vk::device device;
        gpu::vk::queue queue;
        detail::facts facts;
        std::uint64_t engine;
        std::shared_ptr<detail::buffer_pool> pool;
        gpu::vk::shader_compiler compiler;
        bool fuse{true};
        bool overwrite_freed{false};
        std::vector<std::string> unused_tuning{};
        std::map<std::string, gpu::vk::shader> shaders{};
        std::unordered_map<std::string, gpu::vk::compute_pipeline> pipelines{};
    };

    [[nodiscard]] auto resources_of(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<detail::resources, rei::error>;

    class recorder {
      private:
        struct state;

        std::unique_ptr<recorder::state> m_state;

        [[nodiscard]] auto _finished(const std::string& key) const -> std::optional<detail::known_pipeline>;
        auto _finish(const std::string& key, const gpu::vk::compute_pipeline_options& options)
            -> std::expected<detail::known_pipeline, rei::error>;

      public:
        recorder(detail::resources& resources, std::string_view name, detail::hole_source holes = {});
        recorder(const recorder&) = delete;
        auto operator=(const recorder&) -> recorder& = delete;
        ~recorder();

        [[nodiscard]] auto device() const noexcept -> const gpu::vk::device&;
        [[nodiscard]] auto facts() const noexcept -> const detail::facts&;
        [[nodiscard]] auto compiler() const noexcept -> const gpu::vk::shader_compiler&;

        auto shader(const std::string& name, const detail::shader_source& make)
            -> std::expected<gpu::vk::shader, rei::error>;
        [[nodiscard]] auto key_of(std::string_view kernel, std::uint32_t variant,
                                  std::span<const gpu::vk::specialization> constants,
                                  std::optional<std::uint32_t> subgroup_size) -> const std::string&;

        template <typename MakeType>
        auto pipeline(const std::string& key, const MakeType& make)
            -> std::expected<detail::known_pipeline, rei::error> {
            if (const auto finished = _finished(key)) {
                return *finished;
            }

            return make().and_then(
                [&](const gpu::vk::compute_pipeline_options& options)
                    -> std::expected<detail::known_pipeline, rei::error> { return _finish(key, options); });
        }

        auto scratch(ml::dtype dtype, detail::extents extents) -> std::expected<detail::tensor, rei::error>;
        auto ready(std::span<const detail::tensor> operands) -> void;
        auto pass(std::span<const detail::tensor> reads, const detail::tensor& writes)
            -> gpu::vk::compute_pass&;
        auto pass(std::span<const detail::tensor> reads, std::span<const detail::tensor> writes)
            -> gpu::vk::compute_pass&;
        auto commands() -> gpu::vk::commands&;
        auto take_part() -> gpu::vk::commands;
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t;
        [[nodiscard]] auto bind(const detail::tensor& tensor) const -> detail::binding;
    };

    [[nodiscard]] auto limits_of(const gpu::vk::device& device) -> detail::buffer_limits;
    [[nodiscard]] auto most_subgroups(const gpu::vk::device& device) -> std::uint32_t;
    [[nodiscard]] auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error>;
    [[nodiscard]] auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t;
    [[nodiscard]] auto dense_strides(std::span<const std::uint64_t> extents) -> detail::extents;
    [[nodiscard]] auto words(std::span<const std::uint64_t> values)
        -> std::array<std::uint32_t, ml::detail::max_rank>;
    [[nodiscard]] auto strides_of(const detail::tensor& tensor)
        -> std::array<std::uint32_t, ml::detail::max_rank>;
    [[nodiscard]] auto rounded_to(ml::dtype dtype, double number) -> std::expected<double, rei::error>;
    [[nodiscard]] auto merged(std::span<const detail::tensor> operands) -> detail::layout;
    [[nodiscard]] auto contiguous(const detail::tensor& tensor) -> bool;
    [[nodiscard]] auto is_in_place(const detail::tensor& source, const detail::tensor& result) -> bool;
    [[nodiscard]] auto grid_of(std::uint64_t count, std::uint32_t local_size) -> detail::grid;
    [[nodiscard]] auto grid_over(const detail::facts& facts, std::uint64_t down, std::uint64_t across)
        -> detail::grid;
    [[nodiscard]] auto offers(const detail::facts& facts,
                              std::optional<std::span<const gpu::vk::feature>> needed) -> bool;
    [[nodiscard]] auto supports(const detail::facts& facts, ml::dtype dtype, vk::level level) -> bool;
    [[nodiscard]] auto check_words(const detail::facts& facts, ml::dtype dtype)
        -> std::expected<void, rei::error>;
    [[nodiscard]] auto arithmetic(const detail::facts& facts, ml::dtype dtype)
        -> std::expected<ml::path, rei::error>;

    template <typename VariantType>
    constexpr auto variant_of(ml::dtype dtype, ml::path path) noexcept -> VariantType {
        switch (dtype) {
        case ml::dtype::float16:
            if constexpr (requires { VariantType::float16; }) {
                if (path == ml::path::hardware) {
                    return VariantType::float16;
                }
            }

            return VariantType::float16_generic;
        case ml::dtype::bfloat16:
            return VariantType::bfloat16;
        case ml::dtype::float64:
            return path == ml::path::converted ? VariantType::float64_narrowed : VariantType::float64;
        default:
            break;
        }

        if constexpr (requires { VariantType::int8; }) {
            switch (dtype) {
            case ml::dtype::int8:
                return VariantType::int8;
            case ml::dtype::uint8:
                return VariantType::uint8;
            case ml::dtype::int16:
                return VariantType::int16;
            case ml::dtype::uint16:
                return VariantType::uint16;
            case ml::dtype::int32:
                return VariantType::int32;
            case ml::dtype::uint32:
                return VariantType::uint32;
            case ml::dtype::int64:
                return VariantType::int64;
            case ml::dtype::uint64:
                return VariantType::uint64;
            default:
                break;
            }
        } else if constexpr (requires { VariantType::int32; }) {
            if (dtype == ml::dtype::int32 || dtype == ml::dtype::uint32) {
                return VariantType::int32;
            }
        }

        return VariantType::float32;
    }

    template <typename OperandType>
    auto operand_of(const detail::tensor& tensor, const detail::binding& bound) -> OperandType {
        const auto strides = detail::strides_of(tensor);

        return {
            .offset = bound.offset,
            .batch = strides[0],
            .channel = strides[1],
            .row = strides[2],
            .column = strides[3],
        };
    }

    template <typename VariantType>
    auto arithmetic_choice(const detail::facts& facts, ml::dtype dtype) -> detail::chosen {
        return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
            return {
                .path = path,
                .variant = std::to_underlying(detail::variant_of<VariantType>(dtype, path)),
            };
        });
    }

    template <typename VariantType>
    auto word_variant_of(const detail::facts& facts, ml::dtype dtype)
        -> std::expected<VariantType, rei::error> {
        return detail::check_words(facts, dtype).transform([&] -> VariantType {
            switch (ml::bits(dtype)) {
            case 8:
                return VariantType::bits8;
            case 16:
                return VariantType::bits16;
            case 32:
                return VariantType::bits32;
            default:
                return VariantType::bits64;
            }
        });
    }

    template <typename SetType, typename ConstantsType, typename VariantType>
    auto pipeline_of(detail::recorder& recorder, std::string_view kernel, VariantType variant,
                     const std::vector<gpu::vk::specialization>& constants,
                     std::optional<std::uint32_t> subgroup_size = {})
        -> std::expected<detail::known_pipeline, rei::error> {
        const auto& key = recorder.key_of(kernel, std::to_underlying(variant), constants, subgroup_size);

        return recorder.pipeline(key, [&] -> std::expected<gpu::vk::compute_pipeline_options, rei::error> {
            const auto module = std::format("{} {}", kernel, std::to_underlying(variant));
            auto name = module;
            for (const auto& constant : constants) {
                std::format_to(std::back_inserter(name), " {}={}", constant.id, constant.bits);
            }
            if (subgroup_size) {
                std::format_to(std::back_inserter(name), " lanes={}", *subgroup_size);
            }

            auto shader = recorder.shader(
                module, [&] -> std::expected<gpu::vk::shader, rei::error> { return compute(variant); });
            if (!shader) {
                return std::unexpected(std::move(shader).error());
            }
            auto set = gpu::vk::set_layout::make(recorder.device(),
                                                 {.bindings = SetType::bindings(), .pushed = true});
            if (!set) {
                return std::unexpected(std::move(set).error());
            }

            return gpu::vk::compute_pipeline_options{
                .shader = std::move(*shader),
                .specialize = constants,
                .subgroup_size = subgroup_size,
                .sets = {std::move(*set)},
                .push_constant_size = sizeof(ConstantsType),
                .name = std::move(name),
            };
        });
    }

    auto clear(detail::recorder& recorder, const detail::tensor& result) -> detail::recorded;
    auto copy(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result)
        -> detail::recorded;
    auto copied(detail::recorder& recorder, const detail::tensor& source, detail::extents extents)
        -> std::expected<detail::tensor, rei::error>;
    [[nodiscard]] auto pieces_of(detail::recorder& recorder, ml::dtype total, std::uint64_t count,
                                 const detail::tensor& result) -> std::expected<detail::tensor, rei::error>;
    auto add_up(detail::recorder& recorder, const detail::tensor& pieces, detail::tensor result)
        -> detail::recorded;
    auto convert(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result)
        -> detail::recorded;
} // namespace rei::ml::vk::detail
