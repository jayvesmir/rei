#pragma once

#include "rei/net/http/server.hpp"

namespace rei::net::http {
    [[nodiscard]] auto compressed(http::handler handler) -> http::handler;
} // namespace rei::net::http
