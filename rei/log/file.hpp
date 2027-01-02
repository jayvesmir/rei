#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "rei/core/error.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct archiver {
        std::string extension;
        std::function<auto(const std::filesystem::path& from, const std::filesystem::path& into)
                          ->std::expected<void, rei::error>>
            pack;
    };

    struct rotation {
        std::optional<std::uint64_t> size{};
        bool daily{};
        std::optional<std::size_t> keep{};
        std::optional<log::archiver> compress{};
    };

    struct file_options {
        log::level level{log::level::trace};
        log::any_format format{log::text{}};
        std::optional<std::size_t> buffer{};
        log::rotation rotate{};
        std::function<auto(const rei::error&)->void> on_error{};
    };

    namespace detail {
        [[nodiscard]] auto packing_stopped() noexcept -> bool;
    } // namespace detail

    class file {
      private:
        struct state;

        std::shared_ptr<file::state> m_state;

        explicit file(std::shared_ptr<file::state> state) noexcept;

      public:
        [[nodiscard]] static auto open(const std::filesystem::path& path, log::file_options options = {})
            -> std::expected<log::file, rei::error>;

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
