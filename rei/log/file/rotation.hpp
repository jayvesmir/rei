#pragma once

#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "rei/core/error.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/output.hpp"
#include "rei/log/file.hpp"

namespace rei::log::detail {
    using record_time = std::chrono::system_clock::time_point;

    struct rotated_name {
        std::string time;
        std::uint64_t number{1};

        auto operator<=>(const rotated_name& other) const = default;
    };

    struct packing_list {
        log::rotation rotation;
        detail::error_handler on_error;

        std::mutex mutex;
        std::deque<std::filesystem::path> waiting;
        std::filesystem::path current;
        bool running{};
    };

    class rotator {
      private:
        std::filesystem::path m_path;
        std::uint64_t m_size{};
        detail::record_time m_written;
        std::optional<detail::rotated_name> m_last;
        std::optional<detail::record_time> m_failed;

        std::shared_ptr<detail::packing_list> m_list{std::make_shared<detail::packing_list>()};
        std::jthread m_packer;

        rotator() = default;

      public:
        rotator(const rotator&) = delete;
        rotator(rotator&&) = default;
        auto operator=(const rotator&) -> rotator& = delete;
        auto operator=(rotator&&) -> rotator& = default;
        ~rotator();

        [[nodiscard]] static auto make(const std::filesystem::path& path, log::rotation rotation,
                                       detail::error_handler on_error)
            -> std::expected<detail::rotator, rei::error>;

        [[nodiscard]] auto due(std::size_t line, detail::record_time time) const -> bool;
        auto wrote(std::size_t line, detail::record_time time) noexcept -> void;
        [[nodiscard]] auto rotate(detail::record_time time) -> std::expected<detail::system_file, rei::error>;
        [[nodiscard]] auto tidy() -> std::expected<void, rei::error>;
    };
} // namespace rei::log::detail
