#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"

namespace rei::core {
    struct url_parts {
        std::string_view scheme;
        std::string_view username{};
        std::string_view password{};
        std::optional<std::string_view> host{};
        std::optional<std::uint16_t> port{};
        std::string_view path{};
        std::optional<std::string_view> query{};
        std::optional<std::string_view> fragment{};
    };

    [[nodiscard]] auto percent_encode(std::string_view text) -> std::string;
    [[nodiscard]] auto percent_decode(std::string_view text) -> std::string;

    class url_params {
      public:
        using param = std::pair<std::string, std::string>;

      private:
        std::vector<url_params::param> m_params;

      public:
        url_params() = default;
        url_params(std::initializer_list<url_params::param> params) : m_params(params) {}

        [[nodiscard]] static auto parse(std::string_view text) -> core::url_params;
        [[nodiscard]] auto serialize() const -> std::string;

        [[nodiscard]] auto find(std::string_view name) const noexcept -> std::optional<std::string_view>;
        auto add(std::string_view name, std::string_view value) -> void;
        auto set(std::string_view name, std::string_view value) -> void;
        auto remove(std::string_view name) -> void;

        [[nodiscard]] auto begin() const noexcept -> std::vector<url_params::param>::const_iterator {
            return m_params.begin();
        }
        [[nodiscard]] auto end() const noexcept -> std::vector<url_params::param>::const_iterator {
            return m_params.end();
        }

        auto operator==(const url_params&) const -> bool = default;
    };

    namespace detail {
        template <typename String> struct url_fields {
            String scheme;
            String username;
            String password;
            std::optional<String> host;
            std::optional<std::uint16_t> port;
            String path;
            std::optional<String> query;
            std::optional<String> fragment;

            auto operator==(const url_fields&) const -> bool = default;
            auto operator<=>(const url_fields&) const -> std::strong_ordering = default;
        };

        using url_record = detail::url_fields<std::string>;
        using url_record_view = detail::url_fields<std::string_view>;

        template <typename To, typename From>
        auto fields_cast(const detail::url_fields<From>& from) -> detail::url_fields<To> {
            return {
                .scheme = To(from.scheme),
                .username = To(from.username),
                .password = To(from.password),
                .host = std::optional<To>(from.host),
                .port = from.port,
                .path = To(from.path),
                .query = std::optional<To>(from.query),
                .fragment = std::optional<To>(from.fragment),
            };
        }

        template <typename String> auto has_opaque_path(const detail::url_fields<String>& url) -> bool {
            return !url.host && !url.path.starts_with('/');
        }

        auto default_port(std::string_view scheme) -> std::optional<std::uint16_t>;
        [[nodiscard]] auto parse_url(std::string_view input, const detail::url_record_view* base)
            -> std::expected<detail::url_record, rei::error>;
        [[nodiscard]] auto record_from_parts(const core::url_parts& parts)
            -> std::expected<detail::url_record, rei::error>;
        [[nodiscard]] auto record_from_path(const std::filesystem::path& path)
            -> std::expected<detail::url_record, rei::error>;
        [[nodiscard]] auto path_from_record(const detail::url_record_view& url)
            -> std::expected<std::filesystem::path, rei::error>;

        auto serialize_url(const detail::url_record_view& url) -> std::string;
        auto origin_of(const detail::url_record_view& url) -> std::optional<std::string>;
        [[nodiscard]] auto view_serialized(std::string_view text, const detail::url_record& url)
            -> std::expected<detail::url_record_view, rei::error>;

        [[nodiscard]] auto write_scheme(detail::url_record& url, std::string_view value)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_username(detail::url_record& url, std::string_view value)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_password(detail::url_record& url, std::string_view value)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_host(detail::url_record& url, std::string_view value)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_port(detail::url_record& url, std::optional<std::uint16_t> port)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_path(detail::url_record& url, std::string_view value)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_query(detail::url_record& url, std::optional<std::string_view> value)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto write_fragment(detail::url_record& url, std::optional<std::string_view> value)
            -> std::expected<void, rei::error>;
    } // namespace detail

    class url_view {
      private:
        friend class url;

        detail::url_record_view m_fields;

        url_view() = default;

        static auto _from(detail::url_record_view components) -> core::url_view {
            core::url_view result;
            result.m_fields = components;
            return result;
        }

      public:
        // Fails when `text` isn't a valid URL
        [[nodiscard]] static auto make(std::string_view text) -> std::expected<core::url_view, rei::error> {
            auto record = detail::parse_url(text, nullptr);
            if (!record) {
                return std::unexpected(record.error());
            }

            return detail::view_serialized(text, *record).transform(_from);
        }

        [[nodiscard]] auto scheme() const noexcept -> std::string_view { return m_fields.scheme; }
        [[nodiscard]] auto username() const noexcept -> std::string_view { return m_fields.username; }
        [[nodiscard]] auto password() const noexcept -> std::string_view { return m_fields.password; }
        [[nodiscard]] auto host() const noexcept -> std::optional<std::string_view> { return m_fields.host; }
        [[nodiscard]] auto port() const noexcept -> std::optional<std::uint16_t> { return m_fields.port; }
        [[nodiscard]] auto effective_port() const -> std::optional<std::uint16_t> {
            return m_fields.port ? m_fields.port : detail::default_port(m_fields.scheme);
        }
        [[nodiscard]] auto path() const noexcept -> std::string_view { return m_fields.path; }
        [[nodiscard]] auto query() const noexcept -> std::optional<std::string_view> {
            return m_fields.query;
        }
        [[nodiscard]] auto fragment() const noexcept -> std::optional<std::string_view> {
            return m_fields.fragment;
        }
        [[nodiscard]] auto origin() const -> std::optional<std::string> {
            return detail::origin_of(m_fields);
        }
        [[nodiscard]] auto serialize() const -> std::string { return detail::serialize_url(m_fields); }
        [[nodiscard]] auto to_path() const -> std::expected<std::filesystem::path, rei::error> {
            return detail::path_from_record(m_fields);
        }

        auto operator==(const core::url_view&) const -> bool = default;
        auto operator<=>(const core::url_view&) const -> std::strong_ordering = default;
    };

    class url {
      private:
        detail::url_record m_fields;

        url() = default;

        static auto _from(detail::url_record components) -> core::url {
            core::url result;
            result.m_fields = std::move(components);
            return result;
        }

        template <typename Writer, typename Value>
        [[nodiscard]] auto _write(Writer writer, const Value& value) -> std::expected<void, rei::error> {
            auto updated = m_fields;
            if (auto result = writer(updated, value); !result) {
                return result;
            }

            m_fields = std::move(updated);
            return {};
        }

      public:
        explicit url(core::url_view view) : m_fields(detail::fields_cast<std::string>(view.m_fields)) {}

        [[nodiscard]] static auto make(std::string_view input) -> std::expected<core::url, rei::error> {
            return detail::parse_url(input, nullptr).transform(_from);
        }

        [[nodiscard]] static auto make(std::string_view input, core::url_view base)
            -> std::expected<core::url, rei::error> {
            return detail::parse_url(input, &base.m_fields).transform(_from);
        }

        [[nodiscard]] static auto make(const core::url_parts& parts) -> std::expected<core::url, rei::error> {
            return detail::record_from_parts(parts).transform(_from);
        }

        [[nodiscard]] static auto from_path(const std::filesystem::path& path)
            -> std::expected<core::url, rei::error> {
            return detail::record_from_path(path).transform(_from);
        }

        operator core::url_view() const noexcept {
            return url_view::_from(detail::fields_cast<std::string_view>(m_fields));
        }

        [[nodiscard]] auto scheme() const noexcept -> std::string_view { return m_fields.scheme; }
        [[nodiscard]] auto username() const noexcept -> std::string_view { return m_fields.username; }
        [[nodiscard]] auto password() const noexcept -> std::string_view { return m_fields.password; }
        [[nodiscard]] auto host() const noexcept -> std::optional<std::string_view> { return m_fields.host; }
        [[nodiscard]] auto port() const noexcept -> std::optional<std::uint16_t> { return m_fields.port; }
        [[nodiscard]] auto effective_port() const -> std::optional<std::uint16_t> {
            return m_fields.port ? m_fields.port : detail::default_port(m_fields.scheme);
        }
        [[nodiscard]] auto path() const noexcept -> std::string_view { return m_fields.path; }
        [[nodiscard]] auto query() const noexcept -> std::optional<std::string_view> {
            return m_fields.query;
        }
        [[nodiscard]] auto fragment() const noexcept -> std::optional<std::string_view> {
            return m_fields.fragment;
        }
        [[nodiscard]] auto origin() const -> std::optional<std::string> {
            return detail::origin_of(detail::fields_cast<std::string_view>(m_fields));
        }
        [[nodiscard]] auto serialize() const -> std::string {
            return detail::serialize_url(detail::fields_cast<std::string_view>(m_fields));
        }
        [[nodiscard]] auto to_path() const -> std::expected<std::filesystem::path, rei::error> {
            return detail::path_from_record(detail::fields_cast<std::string_view>(m_fields));
        }

        [[nodiscard]] auto scheme(std::string_view value) -> std::expected<void, rei::error> {
            return _write(detail::write_scheme, value);
        }

        [[nodiscard]] auto username(std::string_view value) -> std::expected<void, rei::error> {
            return _write(detail::write_username, value);
        }

        [[nodiscard]] auto password(std::string_view value) -> std::expected<void, rei::error> {
            return _write(detail::write_password, value);
        }

        [[nodiscard]] auto host(std::string_view value) -> std::expected<void, rei::error> {
            if (detail::has_opaque_path(m_fields)) {
                return std::unexpected(rei::error{core::make_error_code(core::error_code::invalid_argument),
                                                  "URLs with an opaque path can't have a host"});
            }

            return _write(detail::write_host, value);
        }

        [[nodiscard]] auto port(std::optional<std::uint16_t> value) -> std::expected<void, rei::error> {
            return _write(detail::write_port, value);
        }

        [[nodiscard]] auto path(std::string_view value) -> std::expected<void, rei::error> {
            if (detail::has_opaque_path(m_fields)) {
                return std::unexpected(rei::error{core::make_error_code(core::error_code::invalid_argument),
                                                  "opaque paths can't be changed"});
            }

            return _write(detail::write_path, value);
        }

        [[nodiscard]] auto query(std::optional<std::string_view> value) -> std::expected<void, rei::error> {
            return _write(detail::write_query, value);
        }

        [[nodiscard]] auto fragment(std::optional<std::string_view> value)
            -> std::expected<void, rei::error> {
            return _write(detail::write_fragment, value);
        }

        auto operator==(const core::url&) const -> bool = default;
        auto operator<=>(const core::url&) const -> std::strong_ordering = default;
    };
} // namespace rei::core

template <> struct std::formatter<rei::core::url_view> : std::formatter<std::string_view> {
    template <typename Context>
    auto format(const rei::core::url_view& url, Context& context) const -> typename Context::iterator {
        return std::formatter<std::string_view>::format(url.serialize(), context);
    }
};

template <> struct std::formatter<rei::core::url> : std::formatter<rei::core::url_view> {};

template <> struct std::hash<rei::core::url_view> {
    auto operator()(const rei::core::url_view& url) const -> std::size_t {
        return std::hash<std::string>{}(url.serialize());
    }
};

template <> struct std::hash<rei::core::url> : std::hash<rei::core::url_view> {};
