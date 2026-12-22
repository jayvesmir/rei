#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/tracks.hpp"
#include "rei/nsh/main.hpp"
#include "rei/nsh/media.hpp"
#include "rei/nsh/nsh.hpp"

namespace rei::nsh::tests {
    using namespace std::chrono_literals;
    using seconds = std::chrono::duration<double>;

    class sound_source {
      private:
        media::sound m_sound;
        std::size_t m_next{};

      public:
        explicit sound_source(media::sound sound) : m_sound(std::move(sound)) {}

        [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_sound.info(); }

        auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
            const auto rest = m_sound.samples().data.subspan(m_next);
            const auto given = rest.first(std::min(rest.size(), into.size()));
            std::ranges::copy(given, into.begin());
            m_next += given.size();
            return given.size();
        }

        auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
            const auto sample = media::time_base{.denominator = info().rate}.to_ticks(time);
            m_next = static_cast<std::size_t>(std::min(sample, m_sound.length())) * info().channels.count;
            return {};
        }
    };

    auto tone(double frequency, seconds length) -> std::expected<media::sound, rei::error> {
        constexpr auto level = 0.1;
        constexpr auto fade = 0.005;
        const auto info = media::sound_info{};
        const auto count = static_cast<std::size_t>(length.count() * info.rate);
        auto values = std::vector<float>{};
        for (auto i = 0uz; i < count; i++) {
            const auto time = static_cast<double>(i) / info.rate;
            const auto gain = level * std::min({1.0, time / fade, (length.count() - time) / fade});
            const auto value = gain * std::sin(2 * std::numbers::pi * frequency * time);
            values.resize(values.size() + info.channels.count, static_cast<float>(value));
        }

        return media::sound::make(info, std::move(values));
    }

    auto saved(const media::sound& sound) -> std::expected<std::filesystem::path, rei::error> {
        return nsh::encoded_from<media::sound>::encode(sound).and_then(
            [](const std::vector<std::byte>& bytes) -> std::expected<std::filesystem::path, rei::error> {
                auto file = std::filesystem::temp_directory_path() / "rei_nsh_listen.wav";
                auto out = std::ofstream{file, std::ios::binary};
                out.write(reinterpret_cast<const char*>(bytes.data()), std::ssize(bytes));
                out.close();
                if (!out) {
                    return std::unexpected(
                        rei::error{std::make_error_code(std::errc::io_error), "failed to write the tone"});
                }

                return file;
            });
    }

    auto said(const rei::error& failed) -> std::string {
        return std::format("{} ({})", failed.code().message(), failed.detail());
    }

    auto said(const nsh::sound& sound) -> std::string {
        const auto length = sound.duration();
        if (!length) {
            return tests::said(length.error());
        }
        if (!*length) {
            return "loading";
        }

        return std::format("ready, {:.2f} s long", seconds{**length}.count());
    }

    auto said(const nsh::audio_player& player) -> std::string {
        constexpr auto names =
            std::array<std::string_view, 6>{"idle", "loading", "playing", "paused", "ended", "failed"};
        const auto state = player.state();
        const auto position = player.position();
        const auto error = player.error();
        if (!state || !position || !error) {
            return "closed";
        }

        const auto place =
            std::format("{} at {:.1f} s", names.at(std::to_underlying(*state)), seconds{*position}.count());
        return *error ? std::format("{}: {}", place, tests::said(**error)) : place;
    }

    template <typename Label, typename Press> auto button(Label label, Press press) -> nsh::button {
        return nsh::button()
            .tw("px-3 py-1 rounded bg-blue-600 active:opacity-60")
            .on_press(std::move(press))
            .child(nsh::text(std::move(label)).tw("text-white"));
    }

    template <typename Played>
    auto row(std::string_view name, const Played& played, nsh::view controls = nsh::view()) -> nsh::view {
        auto play = tests::button(std::string_view{"Play"},
                                  [played] -> std::expected<void, rei::error> { return played.play(); });
        return nsh::view()
            .tw("flex-row items-center gap-3")
            .child(nsh::view().tw("flex-row gap-3 w-44").child(std::move(play)).child(std::move(controls)))
            .child(nsh::text(name).tw("w-64"))
            .child(nsh::text([played] -> std::string { return tests::said(played); }).tw("flex-1"));
    }

    auto listening() -> std::expected<nsh::view, rei::error> {
        const auto click = tests::tone(1'000, 40ms);
        const auto long_tone = tests::tone(440, 2s);
        if (!click || !long_tone) {
            return std::unexpected(click ? long_tone.error() : click.error());
        }

        const auto file = tests::saved(*long_tone);
        auto speaker = media::speaker::make(tests::sound_source{*long_tone});
        if (!file || !speaker) {
            return std::unexpected(file ? speaker.error() : file.error());
        }

        const auto own = nsh::audio_player{*std::move(speaker)};
        const auto looped = nsh::signal{false};
        auto loop = tests::button(
            [looped] -> std::expected<std::string_view, rei::error> {
                return looped.with(
                    [](bool now) -> std::string_view { return now ? "Loop is on" : "Loop is off"; });
            },
            [own, looped] -> std::expected<void, rei::error> {
                return own.looped(!own.looped()).and_then([&] -> std::expected<void, rei::error> {
                    return looped.set(own.looped());
                });
            });
        return nsh::view()
            .tw("p-4 gap-3 bg-white w-screen h-screen")
            .child(tests::row("a tick, nsh::sound", nsh::sound{*click}))
            .child(tests::row("440 Hz for 2 s, the system's player", nsh::audio_player{*file}))
            .child(tests::row("440 Hz for 2 s, rei's own output", own, nsh::view().child(std::move(loop))));
    }
} // namespace rei::nsh::tests

namespace rei::nsh {
    auto make_app() -> nsh::app {
        return nsh::app{
            .root = tests::listening,
            .options =
                {
                    .title = "rei::nsh listen",
                    .app_id = "rei.nsh.listen",
                    .size = nsh::size{.width = 860.0F, .height = 200.0F},
                },
        };
    }
} // namespace rei::nsh
