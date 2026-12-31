#include <string>

#include "rei/core/detail/enum_text.hpp"
#include "rei/net/transport.hpp"

template auto rei::core::detail::enum_text(rei::net::transport_protocol value) -> std::string;
template auto rei::core::detail::enum_text(rei::net::communication_domain value) -> std::string;
template auto rei::core::detail::enum_text(rei::net::shutdown_mode value) -> std::string;
