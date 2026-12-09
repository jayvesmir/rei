#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/error_code.hpp"

extern "C" {
struct rei_nsh_str {
    const char* data;
    std::size_t size;
};

struct rei_nsh_sink {
    void* data;
    auto (*append)(void* data, rei_nsh_str text) -> void;
};

struct rei_nsh_fn {
    void* data;
    auto (*call)(void* data, void* arg) -> std::int32_t;
    auto (*drop)(void* data) -> void;
};

struct rei_nsh_element;
struct rei_nsh_headless;

auto rei_nsh_fail(rei_nsh_str text) -> void;

auto rei_nsh_view(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_text(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_str content) -> std::int32_t;
auto rei_nsh_child(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* child) -> std::int32_t;
auto rei_nsh_on_press(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_element_free(rei_nsh_element* element) -> void;

auto rei_nsh_headless_start(rei_nsh_sink failure, rei_nsh_headless** out, rei_nsh_fn root) -> std::int32_t;
auto rei_nsh_headless_first_render(rei_nsh_sink failure, rei_nsh_headless* app) -> std::int32_t;
auto rei_nsh_headless_wait_for(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_press(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_shows(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str text) -> std::int32_t;
auto rei_nsh_headless_free(rei_nsh_headless* app) -> void;
}

namespace rei::nsh::detail {
    template <auto destroy> struct deleter {
        auto operator()(auto* pointer) const noexcept -> void { destroy(pointer); }
    };

    using element_box = std::unique_ptr<rei_nsh_element, detail::deleter<rei_nsh_element_free>>;
    using headless_box = std::unique_ptr<rei_nsh_headless, detail::deleter<rei_nsh_headless_free>>;

    inline constexpr auto kept_limit = 32uz;

    class kept_errors {
      private:
        std::mutex m_lock;
        std::vector<rei::error> m_errors;

      public:
        auto keep(rei::error error) -> void {
            auto lock = std::scoped_lock{m_lock};
            if (m_errors.size() == detail::kept_limit) {
                m_errors.erase(m_errors.begin());
            }
            m_errors.push_back(std::move(error));
        }

        [[nodiscard]] auto drain() -> std::optional<rei::error> {
            auto lock = std::scoped_lock{m_lock};
            if (m_errors.empty()) {
                return std::nullopt;
            }

            auto first = std::move(m_errors.front());
            m_errors.clear();
            return first;
        }
    };

    inline thread_local detail::kept_errors* kept = nullptr;

    template <typename... Args> using operation = auto (*)(rei_nsh_sink, Args...) -> std::int32_t;

    template <typename... Args>
    [[nodiscard]] auto call(detail::operation<Args...> run, std::type_identity_t<Args>... args)
        -> std::expected<void, rei::error> {
        auto message = std::string{};
        auto sink = rei_nsh_sink{
            .data = &message,
            .append = [](void* data, rei_nsh_str text) noexcept -> void {
                static_cast<std::string*>(data)->append(text.data, text.size);
            },
        };

        auto status = run(sink, args...);
        if (status == 0) {
            return {};
        }

        static_assert(std::to_underlying(nsh::error_code::disposed) == 4 &&
                      std::to_underlying(nsh::error_code::on_engine_thread) == 6 &&
                      std::to_underlying(nsh::error_code::empty_element) == 8 &&
                      std::to_underlying(nsh::error_code::failed) == 11 &&
                      std::to_underlying(nsh::error_code::step) == 12);
        return std::unexpected(rei::error{static_cast<nsh::error_code>(status), std::move(message)});
    }

    template <typename Owner, typename... Args>
    [[nodiscard]] auto make(detail::operation<typename Owner::pointer*, Args...> run,
                            std::type_identity_t<Args>... args) -> std::expected<Owner, rei::error> {
        auto made = typename Owner::pointer{};
        return detail::call(run, &made, args...).transform([&] -> Owner { return Owner{made}; });
    }

    template <typename Run> auto closure(Run run) -> rei_nsh_fn {
        return rei_nsh_fn{
            .data = new Run(std::move(run)),
            .call = [](void* data, void* arg) noexcept -> std::int32_t {
                auto& callable = *static_cast<Run*>(data);
#if defined(__cpp_exceptions)
                auto ran = std::expected<void, rei::error>{};
                try {
                    ran = callable(arg);
                } catch (...) {
                    ran = std::unexpected(rei::error{nsh::error_code::exception});
                }
#else
                auto ran = callable(arg);
#endif
                if (ran) {
                    return 0;
                }

                auto text = std::format("{} ({})", ran.error().code().message(),
                                        ran.error().code().category().name());
                if (!ran.error().detail().empty()) {
                    text += ": " + ran.error().detail();
                }

                if (detail::kept != nullptr) {
                    detail::kept->keep(std::move(ran.error()));
                }

                rei_nsh_fail(rei_nsh_str{.data = text.data(), .size = text.size()});
                return 1;
            },
            .drop = [](void* data) noexcept -> void { delete static_cast<Run*>(data); },
        };
    }
} // namespace rei::nsh::detail
