#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    struct recording {
        media::sound_info info;
        std::vector<float> samples;
        std::chrono::steady_clock::time_point end;
    };

    class recorder {
      private:
        struct state_type;

        std::unique_ptr<state_type> m_state;

        explicit recorder(std::unique_ptr<state_type> state) noexcept;

      public:
        [[nodiscard]] static auto make(const media::sound_info& info)
            -> std::expected<tests::recorder, std::string>;

        recorder(const recorder& other) = delete;
        recorder(recorder&& other) noexcept;
        auto operator=(const recorder& other) -> recorder& = delete;
        auto operator=(recorder&& other) noexcept -> recorder&;
        ~recorder();

        [[nodiscard]] auto heard() const -> tests::recording;
    };

    inline constexpr auto signal_length = std::int64_t{(1 << 24) - 1};
    inline constexpr auto signal_exponent = -44;

    [[nodiscard]] inline auto signal(std::int64_t value) -> float {
        return std::ldexp(static_cast<float>((value % tests::signal_length) + 1), tests::signal_exponent);
    }

    [[nodiscard]] inline auto speaker_required() -> bool {
        const auto* const required = std::getenv("REI_MEDIA_REQUIRE_SPEAKER");
        return required != nullptr && std::string_view{required} == "1";
    }
} // namespace rei::media::tests

#define REI_RECORD_OR_SKIP(name, info)                    \
    auto name = rei::media::tests::recorder::make(info);  \
    if (!name && rei::media::tests::speaker_required()) { \
        FAIL() << name.error();                           \
    }                                                     \
    if (!name) {                                          \
        GTEST_SKIP() << name.error();                     \
    }
