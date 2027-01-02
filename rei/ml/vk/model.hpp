#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/tensor.hpp"

namespace rei::ml::vk::experimental {
    enum class layout : std::uint8_t { packed, per_tensor };

    struct upload_options {
        std::string prefix{};
        std::function<bool(std::string_view)> select{};
        experimental::layout layout{experimental::layout::packed};
        std::optional<std::uint64_t> buffer_size{};
        std::uint64_t staging_size{64ULL * 1024 * 1024};
        bool narrow_float64{false};
        std::string name{};
    };

    class model {
      public:
        struct entry {
            std::string name;
            experimental::tensor_view tensor;
        };

      private:
        friend auto upload(const gpu::vk::device& device, const ml::model& source,
                           const experimental::upload_options& options)
            -> std::expected<experimental::model, rei::error>;

        std::vector<gpu::vk::buffer> m_buffers{};
        std::vector<model::entry> m_entries{};

        auto _place(std::string name, ml::dtype dtype, ml::shape shape, std::size_t buffer,
                    std::uint64_t offset, std::uint64_t size) -> void;

      public:
        [[nodiscard]] auto entries() const noexcept -> std::span<const model::entry>;
        [[nodiscard]] auto find(std::string_view name) const noexcept
            -> std::optional<std::reference_wrapper<const experimental::tensor_view>>;
        [[nodiscard]] auto group(std::string_view prefix) const noexcept -> std::span<const model::entry>;
        [[nodiscard]] auto buffers() const noexcept -> std::span<const gpu::vk::buffer>;
    };

    [[nodiscard]] auto upload(const gpu::vk::device& device, const ml::model& source,
                              const experimental::upload_options& options = {})
        -> std::expected<experimental::model, rei::error>;
    [[nodiscard]] auto upload(const gpu::vk::device& device, const ml::tensor_view& source,
                              std::string name = {}) -> std::expected<experimental::tensor, rei::error>;

    [[nodiscard]] auto read(const gpu::vk::device& device, const experimental::tensor_view& source)
        -> std::expected<ml::tensor, rei::error>;

    [[nodiscard]] auto copy(gpu::vk::commands& commands, const experimental::tensor_view& source,
                            const experimental::tensor_view& destination) -> std::expected<void, rei::error>;
} // namespace rei::ml::vk::experimental
