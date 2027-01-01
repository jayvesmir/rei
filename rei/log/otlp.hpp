#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/record.hpp"
#include "rei/net/http/client.hpp"

namespace rei::log {
    enum class otlp_encoding : std::uint8_t {
        protobuf,
        json,
    };

    struct otlp_options {
        log::level level{log::level::trace};
        std::string endpoint{"http://localhost:4318/v1/logs"};
        log::otlp_encoding encoding{log::otlp_encoding::protobuf};
        bool gzip{};
        std::optional<std::string> service{};
        std::vector<std::pair<std::string, std::string>> resource{};
        net::http::client_options client{};
        std::size_t queue{2048};
        std::size_t batch{512};
        std::chrono::milliseconds delay{1000};
        std::chrono::milliseconds timeout{10'000};
        std::function<auto(const rei::error&)->void> on_error{};
    };

    class otlp {
      private:
        struct state;

        std::shared_ptr<otlp::state> m_state;

        explicit otlp(std::shared_ptr<otlp::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(log::otlp_options options = {})
            -> std::expected<log::otlp, rei::error>;

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) const noexcept -> void;
    };

    [[nodiscard]] auto otlp_environment(log::otlp_options base = {})
        -> std::expected<log::otlp_options, rei::error>;
} // namespace rei::log
