#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>

#include "rei/core/error.hpp"

namespace rei::core {
    class mapped_file {
      private:
        std::span<const std::byte> m_bytes{};

        explicit mapped_file(std::span<const std::byte> bytes) noexcept;

      public:
        mapped_file(const mapped_file&) = delete;
        mapped_file(mapped_file&& other) noexcept;
        auto operator=(const mapped_file&) -> mapped_file& = delete;
        auto operator=(mapped_file&& other) noexcept -> mapped_file&;
        ~mapped_file();

        [[nodiscard]] static auto open(const std::filesystem::path& file)
            -> std::expected<core::mapped_file, rei::error>;

        [[nodiscard]] auto bytes() const noexcept -> std::span<const std::byte>;
    };
} // namespace rei::core
