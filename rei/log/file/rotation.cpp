#include "rei/log/file/rotation.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/output.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/file.hpp"

namespace rei::log::detail {
    namespace {
        using name_view = std::basic_string_view<std::filesystem::path::value_type>;
        using file_time = std::filesystem::file_time_type;

        constexpr auto retry_pause = std::chrono::minutes{1};
        constexpr auto time_layout = std::string_view{"00000000T000000Z"};
        constexpr auto most_digits = 9uz;

        constexpr auto is_digit = [](auto unit) -> bool { return unit >= '0' && unit <= '9'; };

        struct rotated_file {
            detail::rotated_name name;
            bool archived;
            std::filesystem::path path;
        };

        struct rotated_files {
            std::vector<rotated_file> whole;
            std::vector<std::filesystem::path> partial;
        };

        thread_local auto stop_of_this_thread = std::stop_token{};

        auto read_number(name_view text) -> std::optional<std::uint64_t> {
            if (text.empty()) {
                return 1;
            }

            const auto digits = text.substr(1);
            if (text.front() != '.' || digits.empty() || digits.size() > most_digits ||
                digits.front() == '0' || !std::ranges::all_of(digits, is_digit)) {
                return std::nullopt;
            }

            auto number = std::uint64_t{0};
            for (const auto digit : digits) {
                number = (number * 10) + static_cast<std::uint64_t>(digit - '0');
            }

            return number == 1 ? std::nullopt : std::optional{number};
        }

        auto find_rotated(const std::filesystem::path& live, const std::optional<log::archiver>& archiver)
            -> std::expected<rotated_files, rei::error> {
            auto beginning = live.stem();
            beginning += ".";
            const auto plain = live.extension();
            auto archive = plain;
            auto part = plain;
            if (archiver) {
                archive += archiver->extension;
                part = archive;
                part += ".part";
            }

            auto found = rotated_files{};
            auto failed = std::error_code{};
            auto entry = std::filesystem::directory_iterator{live.parent_path(), failed};
            for (; !failed && entry != std::filesystem::directory_iterator{}; entry.increment(failed)) {
                const auto name = entry->path().filename();
                auto rest = name_view{name.native()};
                if (!rest.starts_with(beginning.native())) {
                    continue;
                }
                rest.remove_prefix(beginning.native().size());

                const auto time = rest.substr(0, time_layout.size());
                if (!std::ranges::equal(time, time_layout, [](auto unit, char expected) -> bool {
                        return expected == '0' ? is_digit(unit) : unit == expected;
                    })) {
                    continue;
                }
                rest.remove_prefix(time.size());

                auto unknown = std::error_code{};
                if (!std::filesystem::is_regular_file(entry->symlink_status(unknown))) {
                    continue;
                }

                const auto number_before = [rest](name_view ending) -> std::optional<std::uint64_t> {
                    return rest.ends_with(ending) ? read_number(rest.substr(0, rest.size() - ending.size()))
                                                  : std::nullopt;
                };
                const auto not_packed = number_before(plain.native());
                const auto number = not_packed ? not_packed : number_before(archive.native());
                if (number) {
                    found.whole.push_back({
                        .name =
                            {
                                .time = time | std::views::transform([](auto unit) -> char {
                                            return static_cast<char>(unit);
                                        }) |
                                        std::ranges::to<std::string>(),
                                .number = *number,
                            },
                        .archived = !not_packed,
                        .path = entry->path(),
                    });
                } else if (number_before(part.native())) {
                    found.partial.push_back(entry->path());
                }
            }
            if (failed) {
                return std::unexpected(
                    rei::error{failed, "failed to list " + core::detail::path_text(live.parent_path())});
            }

            std::ranges::sort(found.whole, {}, &rotated_file::name);
            return found;
        }

        auto pack_waiting(const std::stop_token& stop, const std::shared_ptr<detail::packing_list>& list)
            -> void {
            stop_of_this_thread = stop;

            while (true) {
                {
                    const auto lock = std::scoped_lock{list->mutex};
                    if (stop.stop_requested() || list->waiting.empty()) {
                        list->current.clear();
                        list->running = false;
                        return;
                    }
                    list->current = std::move(list->waiting.front());
                    list->waiting.pop_front();
                }

                const auto& from = list->current;
                auto archive = from;
                archive += list->rotation.compress->extension;
                auto part = archive;
                part += ".part";

                auto failed = std::error_code{};
                const auto packed = detail::guarded([&] -> std::expected<void, rei::error> {
                    if (auto written = list->rotation.compress->pack(from, part); !written) {
                        return written;
                    }

                    const auto lock = std::scoped_lock{list->mutex};
                    if (std::filesystem::exists(from, failed)) {
                        std::filesystem::rename(part, archive, failed);
                    }
                    if (failed) {
                        return std::unexpected(
                            rei::error{failed, "failed to rename " + core::detail::path_text(part)});
                    }

                    std::filesystem::remove(from, failed);
                    if (failed) {
                        return std::unexpected(
                            rei::error{failed, "failed to remove " + core::detail::path_text(from)});
                    }

                    return {};
                });

                if (std::filesystem::is_regular_file(std::filesystem::symlink_status(part, failed))) {
                    std::filesystem::remove(part, failed);
                }
                if (!packed && !stop.stop_requested() && std::filesystem::exists(from, failed)) {
                    detail::fail(packed.error(), list->on_error);
                }
            }
        }
    } // namespace

    auto packing_stopped() noexcept -> bool {
        return stop_of_this_thread.stop_requested();
    }

    rotator::~rotator() {
        if (m_packer.get_id() == std::this_thread::get_id()) {
            m_packer.request_stop();
            m_packer.detach();
        }
    }

    auto rotator::make(const std::filesystem::path& path, log::rotation rotation,
                       detail::error_handler on_error) -> std::expected<detail::rotator, rei::error> {
        auto failed = std::error_code{};
        auto live = std::filesystem::is_symlink(path, failed) ? std::filesystem::canonical(path, failed)
                                                              : std::filesystem::absolute(path, failed);
        const auto size = failed ? 0 : std::filesystem::file_size(live, failed);
        const auto changed = failed ? file_time{} : std::filesystem::last_write_time(live, failed);
        if (failed) {
            return std::unexpected(rei::error{failed, "failed to inspect " + core::detail::path_text(path)});
        }

        auto made = detail::rotator{};
        made.m_path = std::move(live);
        made.m_size = size;
        made.m_written = std::chrono::system_clock::now() -
                         std::chrono::duration_cast<std::chrono::system_clock::duration>(
                             file_time::clock::now() - changed);

        const auto found = find_rotated(made.m_path, rotation.compress);
        if (!found) {
            return std::unexpected(found.error());
        }
        if (!found->whole.empty()) {
            made.m_last = found->whole.back().name;
        }

        made.m_list->rotation = std::move(rotation);
        made.m_list->on_error = std::move(on_error);
        for (const auto& partial : found->partial) {
            std::filesystem::remove(partial, failed);
            if (failed) {
                detail::fail(rei::error{failed, "failed to remove " + core::detail::path_text(partial)},
                             made.m_list->on_error);
            }
        }
        if (const auto tidied = made.tidy(); !tidied) {
            detail::fail(tidied.error(), made.m_list->on_error);
        }

        return made;
    }

    auto rotator::due(std::size_t line, detail::record_time time) const -> bool {
        if (m_failed) {
            return std::chrono::abs(time - *m_failed) >= retry_pause;
        }
        if (m_size == 0) {
            return false;
        }

        const auto& rotation = m_list->rotation;
        if (rotation.size && m_size + line > *rotation.size) {
            return true;
        }

        const auto day_of = [](detail::record_time moment) -> std::chrono::sys_days {
            const auto second = std::chrono::floor<std::chrono::seconds>(moment);
            return std::chrono::floor<std::chrono::days>(second + detail::local_offset(second));
        };
        return rotation.daily &&
               std::chrono::floor<std::chrono::minutes>(m_written) <
                   std::chrono::floor<std::chrono::minutes>(time) &&
               day_of(m_written) < day_of(time);
    }

    auto rotator::wrote(std::size_t line, detail::record_time time) noexcept -> void {
        m_written = m_size == 0 ? time : std::max(m_written, time);
        m_size += line;
    }

    auto rotator::rotate(detail::record_time time) -> std::expected<detail::system_file, rei::error> {
        m_failed = time;

        auto name = detail::rotated_name{};
        detail::append_timestamp(name.time, time, std::nullopt);
        std::erase_if(name.time, [](char unit) -> bool { return unit == '-' || unit == ':'; });
        if (m_last >= name) {
            name = {.time = m_last->time, .number = m_last->number + 1};
        }

        auto old = m_path;
        old.replace_extension(name.time + (name.number == 1 ? "" : "." + std::to_string(name.number)));
        old += m_path.extension();
        const auto refused = detail::rename_open_file(m_path, old);
        const auto gone = refused == std::errc::no_such_file_or_directory;
        if (refused && !gone) {
            return std::unexpected(
                rei::error{refused, "failed to rename " + core::detail::path_text(m_path)});
        }

        auto next = detail::system_file::appending(m_path);
        if (!next) {
            if (!gone) {
                std::ignore = detail::rename_open_file(old, m_path);
            }
            return std::unexpected(
                rei::error{next.error(), "failed to open " + core::detail::path_text(m_path)});
        }

        m_size = 0;
        if (!gone) {
            m_last = std::move(name);
        }
        m_failed.reset();
        return std::move(*next);
    }

    auto rotator::tidy() -> std::expected<void, rei::error> {
        const auto& rotation = m_list->rotation;
        if (!rotation.keep && !rotation.compress) {
            return {};
        }

        const auto lock = std::scoped_lock{m_list->mutex};
        const auto found = find_rotated(m_path, rotation.compress);
        if (!found) {
            return std::unexpected(found.error());
        }

        m_list->waiting.clear();
        auto tidied = std::expected<void, rei::error>{};
        auto kept = 0uz;
        auto last = std::optional<detail::rotated_name>{};
        for (const auto& file : found->whole | std::views::reverse) {
            if (last != file.name) {
                last = file.name;
                kept++;
            }

            if (rotation.keep && kept > *rotation.keep) {
                auto failed = std::error_code{};
                std::filesystem::remove(file.path, failed);
                if (failed && tidied) {
                    tidied = std::unexpected(
                        rei::error{failed, "failed to remove " + core::detail::path_text(file.path)});
                }
            } else if (rotation.compress && !file.archived && file.path != m_list->current) {
                m_list->waiting.push_front(file.path);
            }
        }

        if (m_list->waiting.empty() || m_list->running) {
            return tidied;
        }

        return detail::guarded([&] -> std::expected<void, rei::error> {
            m_packer = std::jthread{pack_waiting, m_list};
            m_list->running = true;
            return tidied;
        });
    }
} // namespace rei::log::detail
