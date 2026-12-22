#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace rei::log::detail {
    class standard_stream {
      private:
        std::uint32_t m_number;
        std::mutex m_mutex;

        explicit standard_stream(std::uint32_t number) noexcept : m_number(number) {}

      public:
        [[nodiscard]] static auto error() -> detail::standard_stream&;
        [[nodiscard]] static auto output() -> detail::standard_stream&;

        [[nodiscard]] auto shows_color() const -> bool;
        [[nodiscard]] auto write(std::string_view text) -> std::error_code;
    };

    class system_file {
      private:
        std::optional<std::intptr_t> m_handle;

        explicit system_file(std::intptr_t handle) noexcept : m_handle(handle) {}

      public:
        system_file(const system_file&) = delete;
        system_file(system_file&& other) noexcept : m_handle(std::exchange(other.m_handle, std::nullopt)) {}
        auto operator=(const system_file&) -> system_file& = delete;
        auto operator=(system_file&& other) noexcept -> system_file& {
            std::swap(m_handle, other.m_handle);
            return *this;
        }
        ~system_file();

        [[nodiscard]] static auto appending(const std::filesystem::path& path)
            -> std::expected<detail::system_file, std::error_code>;
        [[nodiscard]] static auto replacing(const std::filesystem::path& path)
            -> std::expected<detail::system_file, std::error_code>;
        [[nodiscard]] static auto reading(const std::filesystem::path& path)
            -> std::expected<detail::system_file, std::error_code>;

        [[nodiscard]] auto read(std::span<std::byte> bytes) const
            -> std::expected<std::size_t, std::error_code>;
        [[nodiscard]] auto write(std::span<const std::byte>& rest) const -> std::error_code;
    };

    [[nodiscard]] auto rename_open_file(const std::filesystem::path& from, const std::filesystem::path& into)
        -> std::error_code;

    [[nodiscard]] inline auto path_text(const std::filesystem::path& path) -> std::string {
        const auto text = path.u8string();
        return {text.begin(), text.end()};
    }
} // namespace rei::log::detail
