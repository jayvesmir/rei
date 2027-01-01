#pragma once

#include <expected>
#include <filesystem>
#include <string>

#include "rei/core/error.hpp"
#include "rei/net/http/server.hpp"

namespace rei::net::http {
    [[nodiscard]] auto serve_folder(const std::filesystem::path& folder, std::string wildcard)
        -> std::expected<http::handler, rei::error>;
} // namespace rei::net::http
