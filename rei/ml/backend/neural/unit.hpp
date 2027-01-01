#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/device.hpp"

namespace rei::ml::backend::neural {
    class program;

    using surface = std::shared_ptr<void>;

    class unit {
      private:
        gpu::metal::device m_device;

        explicit unit(gpu::metal::device device) noexcept;

      public:
        [[nodiscard]] static auto open(const gpu::metal::device& device)
            -> std::expected<neural::unit, rei::error>;

        [[nodiscard]] static auto make_surface(std::uint64_t bytes) -> neural::surface;
        [[nodiscard]] static auto bytes_of(const neural::surface& surface) -> std::span<std::byte>;

        [[nodiscard]] static auto compile(std::string_view text, std::span<const std::byte> weights)
            -> std::expected<std::shared_ptr<const neural::program>, rei::error>;
        [[nodiscard]] auto submit(std::shared_ptr<const neural::program> program,
                                  std::vector<neural::surface> inputs, neural::surface result) const
            -> std::expected<gpu::metal::ticket, rei::error>;
    };
} // namespace rei::ml::backend::neural
