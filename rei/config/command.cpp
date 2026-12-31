#include <algorithm>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/config/config.hpp"
#include "rei/config/detail.hpp"
#include "rei/config/error_code.hpp"
#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/log/console.hpp"
#include "rei/log/format.hpp"
#include "rei/log/print.hpp"

namespace rei::config {
    namespace {
        auto invalid_schema(std::string detail,
                            std::source_location location = std::source_location::current())
            -> std::unexpected<rei::error> {
            return std::unexpected(rei::error{error_code::invalid_schema, std::move(detail), location});
        }

        constexpr auto is_lower(char unit) -> bool {
            return unit >= 'a' && unit <= 'z';
        }

        constexpr auto is_upper(char unit) -> bool {
            return unit >= 'A' && unit <= 'Z';
        }

        constexpr auto is_digit(char unit) -> bool {
            return unit >= '0' && unit <= '9';
        }

        constexpr auto is_segment(std::string_view text) -> bool {
            if (text.empty() || !is_lower(text.front()) || text.back() == '_') {
                return false;
            }

            for (auto i = 1uz; i < text.size(); i++) {
                const auto valid =
                    text[i] == '_' ? text[i - 1] != '_' : is_lower(text[i]) || is_digit(text[i]);
                if (!valid) {
                    return false;
                }
            }

            return true;
        }

        constexpr auto is_key(std::string_view text) -> bool {
            return !text.empty() &&
                   std::ranges::all_of(std::views::split(text, '.'), [](auto segment) -> bool {
                       return is_segment(std::string_view{segment});
                   });
        }
    } // namespace

    auto detail::origin_prefix(const config::origin& origin) -> std::string {
        if (origin.line == 0) {
            return origin.source.empty() ? std::string{} : std::format("{}: ", origin.source);
        }
        if (origin.source.empty()) {
            return std::format("{}: ", origin.line);
        }

        return std::format("{}:{}: ", origin.source, origin.line);
    }

    command::command(std::string_view name, const config::command_info& info)
        : m_name(name), m_full_name(name), m_help(info.help), m_version(info.version),
          m_env_prefix(info.env_prefix.empty() ? std::string{} : std::format("{}__", info.env_prefix)),
          m_on_warning(info.on_warning) {}

    auto command::_add(std::string_view key, std::unique_ptr<detail::binding> target,
                       const config::option_info& info, detail::entry_kind kind) -> void {
        const auto derived = !info.env && !m_env_prefix.empty();

        std::optional<std::string> long_name;
        if (!info.long_name.empty()) {
            long_name = info.long_name;
        } else if (kind == detail::entry_kind::option) {
            long_name = key;
        }

        std::optional<std::string> env_name;
        if (derived) {
            env_name = detail::env_name(m_env_prefix, key);
        } else if (info.env && !info.env->empty()) {
            env_name = *info.env;
        }

        std::string value_name{info.value_name};
        if (value_name.empty()) {
            value_name = std::ranges::to<std::string>(key.substr(key.rfind('.') + 1) |
                                                      std::views::transform(core::to_ascii_upper));
        }

        m_entries.push_back({
            .kind = kind,
            .key = std::string{key},
            .long_name = std::move(long_name),
            .short_name = info.short_name == 0 ? std::nullopt : std::optional{info.short_name},
            .value_name = std::move(value_name),
            .help = std::string{info.help},
            .env_name = std::move(env_name),
            .env_derived = derived,
            .required = info.required,
            .hidden = info.hidden,
            .config_file = info.config_file,
            .target = std::move(target),
        });
    }

    auto command::subcommand(std::string_view name, std::string_view help) -> config::command& {
        auto& child = m_subcommands.emplace_back(name, config::command_info{.help = help});
        child.m_full_name = std::format("{} {}", m_full_name, name);
        child.m_env_prefix = m_env_prefix;

        return child;
    }

    auto command::_validate(std::span<const std::reference_wrapper<const detail::entry>> inherited) const
        -> std::expected<void, rei::error> {
        std::vector<std::reference_wrapper<const detail::entry>> visible{inherited.begin(), inherited.end()};
        auto variadic = false;
        auto optional = false;

        for (auto i = 0uz; i < m_entries.size(); i++) {
            const auto& entry = m_entries[i];
            const auto earlier = std::span{m_entries}.first(i);

            if (!is_key(entry.key)) {
                return invalid_schema(std::format("invalid key '{}'", entry.key));
            }
            if (std::ranges::contains(visible, entry.key, &detail::entry::key)) {
                return invalid_schema(std::format("duplicate key '{}'", entry.key));
            }

            if (entry.env_name && !entry.env_derived) {
                if (!m_env_prefix.empty() && entry.env_name->starts_with(m_env_prefix)) {
                    return invalid_schema(
                        std::format("environment name '{}' starts with '{}'", *entry.env_name, m_env_prefix));
                }
                if (std::ranges::contains(visible, entry.env_name, &detail::entry::env_name)) {
                    return invalid_schema(std::format("duplicate environment name '{}'", *entry.env_name));
                }
            }

            if (entry.config_file) {
                if (!entry.target->paths()) {
                    return invalid_schema(
                        std::format("configuration file option '{}' is not a path", entry.key));
                }
                if (std::ranges::contains(visible, true, &detail::entry::config_file)) {
                    return invalid_schema(
                        std::format("'{}' is a second configuration file option", entry.key));
                }
            }

            visible.emplace_back(entry);

            if (entry.kind == detail::entry_kind::argument) {
                if (entry.long_name || entry.short_name) {
                    return invalid_schema(std::format("argument '{}' has an option name", entry.key));
                }
                if (!m_subcommands.empty()) {
                    return invalid_schema(
                        std::format("argument '{}' is on a command with subcommands", entry.key));
                }
                if (variadic) {
                    return invalid_schema(std::format("argument '{}' follows a variadic one", entry.key));
                }
                if (entry.required && optional) {
                    return invalid_schema(
                        std::format("required argument '{}' follows an optional one", entry.key));
                }

                variadic = entry.target->kind() == detail::binding_kind::list;
                optional = !entry.required;
                continue;
            }

            if (!is_key(*entry.long_name)) {
                return invalid_schema(std::format("invalid option name '--{}'", *entry.long_name));
            }
            if (std::ranges::contains(earlier, entry.long_name, &detail::entry::long_name)) {
                return invalid_schema(std::format("duplicate option name '--{}'", *entry.long_name));
            }

            if (!entry.short_name) {
                continue;
            }

            const auto name = *entry.short_name;
            if (!is_lower(name) && !is_upper(name) && !is_digit(name)) {
                return invalid_schema(std::format("invalid short name for '{}'", entry.key));
            }
            if (std::ranges::contains(earlier, entry.short_name, &detail::entry::short_name)) {
                return invalid_schema(std::format("duplicate option name '-{}'", name));
            }
        }

        for (auto child = m_subcommands.begin(); child != m_subcommands.end(); child++) {
            if (!is_segment(child->m_name)) {
                return invalid_schema(std::format("invalid command name '{}'", child->m_name));
            }
            if (std::ranges::contains(m_subcommands.begin(), child, child->m_name, &command::m_name)) {
                return invalid_schema(std::format("duplicate command '{}'", child->m_name));
            }
            if (auto valid = child->_validate(visible); !valid) {
                return valid;
            }
        }

        return {};
    }

    auto command::_deselect() noexcept -> void {
        m_selected = false;

        for (auto& child : m_subcommands) {
            child._deselect();
        }
    }

    auto command::_active() const -> const config::command& {
        const auto chosen = std::ranges::find(m_subcommands, true, &command::m_selected);
        return chosen == m_subcommands.end() ? *this : chosen->_active();
    }

    auto command::_active_entries() const -> std::vector<std::reference_wrapper<const detail::entry>> {
        std::vector<std::reference_wrapper<const detail::entry>> entries{m_entries.begin(), m_entries.end()};

        const auto chosen = std::ranges::find(m_subcommands, true, &command::m_selected);
        if (chosen != m_subcommands.end()) {
            const auto deeper = chosen->_active_entries();
            entries.insert(entries.end(), deeper.begin(), deeper.end());
        }

        return entries;
    }

    auto command::_keys() const -> std::vector<std::string> {
        auto keys =
            std::ranges::to<std::vector<std::string>>(m_entries | std::views::transform(&detail::entry::key));

        for (const auto& child : m_subcommands) {
            const auto deeper = child._keys();
            keys.insert(keys.end(), deeper.begin(), deeper.end());
        }

        return keys;
    }

    auto command::_derives_name_of(std::string_view key) const -> bool {
        return std::ranges::any_of(m_entries,
                                   [&](const detail::entry& candidate) -> bool {
                                       return candidate.env_derived && candidate.key == key;
                                   }) ||
               std::ranges::any_of(m_subcommands, [&](const config::command& child) -> bool {
                   return child._derives_name_of(key);
               });
    }

    auto command::_warn(const rei::error& warning) const -> void {
        if (m_on_warning) {
            m_on_warning(warning);
        } else {
            log::warning(log::console{{.format = log::pattern{"{level}: {message}"}, .color = false}}, "{}",
                         warning.detail());
        }
    }

    auto command::_assign(const detail::entry& entry, std::span<const config::layer> layers) const
        -> std::expected<bool, rei::error> {
        std::vector<std::reference_wrapper<const config::value>> winning;

        for (const auto& layer : layers | std::views::reverse) {
            for (const auto& value : layer) {
                if (value.key == entry.key) {
                    winning.emplace_back(value);
                }
            }

            if (!winning.empty()) {
                break;
            }
        }

        if (winning.empty()) {
            return false;
        }

        const auto takes_one = entry.target->kind() != detail::binding_kind::list;
        const auto emptied = std::ranges::find(winning, value_kind::empty_list, &config::value::kind);
        if (takes_one && emptied != winning.end()) {
            return std::unexpected(rei::error{
                error_code::unsupported_value,
                std::format("{}{}: an empty array is not supported",
                            detail::origin_prefix(emptied->get().origin), entry.key),
            });
        }

        std::erase_if(winning, [](const config::value& candidate) -> bool {
            return candidate.kind == value_kind::empty_list;
        });

        const auto texts = std::ranges::to<std::vector<std::string_view>>(
            winning | std::views::transform(&config::value::text));

        if (auto assigned = entry.target->assign(texts); !assigned) {
            const auto& rejected = winning[assigned.error().index].get();
            const auto named = rejected.origin.line == 0 && !rejected.origin.source.empty();

            return std::unexpected(rei::error{error_code::invalid_value,
                                              std::format("{}{}{}", detail::origin_prefix(rejected.origin),
                                                          named ? "" : std::format("{}: ", entry.key),
                                                          assigned.error().reason)});
        }

        if (takes_one && winning.size() > 1 && winning.back().get().origin.line != 0) {
            _warn(rei::error{
                error_code::unsupported_value,
                std::format("{}{}: takes one value, so only the last of {} is used",
                            detail::origin_prefix(winning.back().get().origin), entry.key, winning.size()),
            });
        }

        return true;
    }

    auto command::load(int argc, const char* const* argv) -> std::expected<void, rei::error> {
        auto args = read_args(argc, argv);
        if (!args) {
            return std::unexpected(std::move(args).error());
        }

        auto env = read_env();
        if (!env) {
            return std::unexpected(std::move(env).error());
        }

        std::vector<config::layer> layers;
        layers.push_back(*std::move(env));
        layers.push_back(*std::move(args));

        const auto entries = _active_entries();
        const auto option = std::ranges::find(entries, true, &detail::entry::config_file);

        if (option != entries.end()) {
            const detail::entry& entry = *option;

            const auto given = _assign(entry, layers);
            if (!given) {
                return std::unexpected(given.error());
            }

            const auto paths = entry.target->paths();
            std::vector<config::layer> files;

            for (const auto& path : *paths) {
                auto file = config::read_toml(path);

                if (file) {
                    files.push_back(*std::move(file));
                } else if (*given || file.error().code() != std::errc::no_such_file_or_directory) {
                    return std::unexpected(std::move(file).error());
                }
            }

            std::ranges::move(layers, std::back_inserter(files));
            layers = std::move(files);
        }

        return apply(layers);
    }

    auto command::apply(std::span<const config::layer> layers) -> std::expected<void, rei::error> {
        if (auto valid = _validate(); !valid) {
            return valid;
        }

        const auto keys = _keys();

        for (const auto& layer : layers) {
            std::vector<std::string_view> unknown;

            for (const auto& value : layer) {
                const auto lists = value.kind == value_kind::list_of_lists;
                const auto declared = [&](std::string_view key) -> bool {
                    return key == value.key || key.starts_with(std::format("{}.", value.key));
                };

                if ((lists || value.kind == value_kind::list_of_tables) &&
                    std::ranges::any_of(keys, declared)) {
                    return std::unexpected(rei::error{
                        error_code::unsupported_value,
                        std::format("{}{}: an array of {} is not supported",
                                    detail::origin_prefix(value.origin), value.key,
                                    lists ? "arrays" : "tables"),
                    });
                }
                if (std::ranges::contains(keys, value.key) || std::ranges::contains(unknown, value.key)) {
                    continue;
                }

                unknown.push_back(value.key);

                _warn(rei::error{error_code::unknown_key,
                                 std::format("{}unknown key '{}'{}", detail::origin_prefix(value.origin),
                                             value.key, detail::did_you_mean(value.key, keys))});
            }
        }

        std::string missing;
        for (const detail::entry& entry : _active_entries()) {
            const auto assigned = _assign(entry, layers);
            if (!assigned) {
                return std::unexpected(assigned.error());
            }
            if (*assigned || !entry.required) {
                continue;
            }

            missing += missing.empty() ? "missing required " : ", ";
            missing += entry.kind == detail::entry_kind::argument
                           ? std::format("argument <{}>", entry.value_name)
                           : std::format("option '--{}'", *entry.long_name);
        }

        if (!missing.empty()) {
            return std::unexpected(rei::error{error_code::missing_required, std::move(missing)});
        }

        return {};
    }
} // namespace rei::config
