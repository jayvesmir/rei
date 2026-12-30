#include "rei/log/file.hpp"

#include <atomic>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/output.hpp"
#include "rei/log/file/rotation.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    struct file::state {
      private:
        std::filesystem::path m_path;
        log::any_format m_format;
        std::size_t m_capacity;
        detail::error_handler m_on_error;

        std::mutex m_mutex;
        detail::system_file m_output;
        std::optional<detail::rotator> m_rotator;
        std::string m_waiting;

        auto _write_out() -> std::expected<void, rei::error> {
            auto rest = std::as_bytes(std::span{m_waiting});
            const auto failed = m_output.write(rest);
            m_waiting.erase(0, m_waiting.size() - rest.size());
            if (failed) {
                return std::unexpected(
                    rei::error{failed, "failed to write " + core::detail::path_text(m_path)});
            }

            return {};
        }

      public:
        std::atomic<log::level> level;

        explicit state(std::filesystem::path path, log::file_options options, detail::system_file output,
                       std::optional<detail::rotator> rotator)
            : m_path(std::move(path)), m_format(std::move(options.format)),
              m_capacity(options.buffer.value_or(0)), m_on_error(std::move(options.on_error)),
              m_output(std::move(output)), m_rotator(std::move(rotator)), level(options.level) {}
        state(const state&) = delete;
        state(state&&) = delete;
        auto operator=(const state&) -> state& = delete;
        auto operator=(state&&) -> state& = delete;
        ~state() {
            if (const auto written = _write_out(); !written) {
                detail::fail(written.error(), m_on_error);
            }
        }

        auto write(const log::record& record) -> std::expected<void, rei::error> {
            auto line = std::string{};
            detail::render(m_format, record, false, line);
            line += '\n';

            auto rotated = std::expected<bool, rei::error>{false};
            auto written = std::expected<void, rei::error>{};
            {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_rotator && m_rotator->due(line.size(), record.time) && _write_out()) {
                    rotated = m_rotator->rotate(record.time).transform([&](detail::system_file next) -> bool {
                        m_output = std::move(next);
                        return true;
                    });
                }

                if (!m_waiting.empty() && m_waiting.size() + line.size() > m_capacity) {
                    written = _write_out();
                }
                if (written) {
                    m_waiting += line;
                    if (m_rotator) {
                        m_rotator->wrote(line.size(), record.time);
                    }
                    if (m_waiting.size() >= m_capacity || record.level >= log::level::error) {
                        written = _write_out();
                    }
                }
            }

            const auto tidied = rotated.and_then([this](bool done) -> std::expected<void, rei::error> {
                return done ? m_rotator->tidy() : std::expected<void, rei::error>{};
            });
            if (!tidied) {
                detail::fail(tidied.error(), m_on_error);
            }

            return written;
        }

        auto flush() -> std::expected<void, rei::error> {
            const auto lock = std::scoped_lock{m_mutex};
            return _write_out();
        }
    };

    file::file(std::shared_ptr<file::state> state) noexcept : m_state(std::move(state)) {}

    auto file::open(const std::filesystem::path& path, log::file_options options)
        -> std::expected<log::file, rei::error> {
        const auto& [size, daily, keep, compress] = options.rotate;
        const auto rotates = size || daily;
        if (compress && (compress->extension.empty() || !compress->pack)) {
            return std::unexpected(rei::error{core::error_code::invalid_argument,
                                              "an archiver needs an extension and something that packs"});
        }
        if (!rotates && (keep || compress)) {
            return std::unexpected(rei::error{core::error_code::invalid_argument,
                                              "keep and compress need a rotation by size or daily"});
        }

        auto output = detail::system_file::appending(path);
        if (!output) {
            return std::unexpected(
                rei::error{output.error(), "failed to open " + core::detail::path_text(path)});
        }

        auto rotator = std::optional<detail::rotator>{};
        if (rotates) {
            auto made = detail::rotator::make(path, std::move(options.rotate), options.on_error);
            if (!made) {
                return std::unexpected(made.error());
            }
            rotator = std::move(*made);
        }

        return log::file{
            std::make_shared<file::state>(path, std::move(options), std::move(*output), std::move(rotator)),
        };
    }

    auto file::level() const noexcept -> log::level {
        return m_state->level.load(std::memory_order_relaxed);
    }

    auto file::level(log::level level) const noexcept -> void {
        m_state->level.store(level, std::memory_order_relaxed);
    }

    auto file::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level < level()) {
            return {};
        }

        return m_state->write(record);
    }

    auto file::flush() const -> std::expected<void, rei::error> {
        return m_state->flush();
    }
} // namespace rei::log
