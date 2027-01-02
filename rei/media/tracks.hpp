#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media {
    enum class matrix : std::uint8_t { identity = 0, bt709 = 1, unspecified = 2, bt601 = 6, bt2020 = 9 };
    enum class range : std::uint8_t { limited, full };
    enum class chroma_siting : std::uint8_t {
        left = 0,
        center = 1,
        top_left = 2,
        top = 3,
        bottom_left = 4,
        bottom = 5,
        unspecified = 6,
    };
    enum class frame_format : std::uint8_t { nv12, p010, p012 };

    using ticks = std::int64_t;

    struct time_base {
        std::uint32_t numerator{1};
        std::uint32_t denominator{1};

        [[nodiscard]] auto to_duration(media::ticks time) const noexcept -> std::chrono::nanoseconds;
        [[nodiscard]] auto to_ticks(std::chrono::nanoseconds time) const noexcept -> media::ticks;
    };

    struct frame_rate {
        std::uint32_t numerator{};
        std::uint32_t denominator{};
    };

    struct frame_info {
        std::uint32_t width{};
        std::uint32_t height{};
        media::frame_format format{media::frame_format::nv12};
        media::color_space color{};
        media::matrix matrix{media::matrix::bt709};
        media::range range{media::range::limited};
        media::chroma_siting siting{media::chroma_siting::unspecified};
    };

    struct video_stream {
        std::string codec;
        std::vector<std::byte> config;
        media::frame_info frames;
        media::orientation orientation{media::orientation::upright};
        media::time_base time_base{};
        std::optional<media::frame_rate> rate{};
        std::optional<media::ticks> duration{};
        std::optional<media::mastering_display> mastering{};
        std::optional<media::content_light_level> light_level{};
    };

    namespace channel {
        inline constexpr auto front_left = std::uint32_t{0x1};
        inline constexpr auto front_right = std::uint32_t{0x2};
        inline constexpr auto front_center = std::uint32_t{0x4};
        inline constexpr auto low_frequency = std::uint32_t{0x8};
        inline constexpr auto back_left = std::uint32_t{0x10};
        inline constexpr auto back_right = std::uint32_t{0x20};
        inline constexpr auto front_left_of_center = std::uint32_t{0x40};
        inline constexpr auto front_right_of_center = std::uint32_t{0x80};
        inline constexpr auto back_center = std::uint32_t{0x100};
        inline constexpr auto side_left = std::uint32_t{0x200};
        inline constexpr auto side_right = std::uint32_t{0x400};
        inline constexpr auto top_center = std::uint32_t{0x800};
        inline constexpr auto top_front_left = std::uint32_t{0x1000};
        inline constexpr auto top_front_center = std::uint32_t{0x2000};
        inline constexpr auto top_front_right = std::uint32_t{0x4000};
        inline constexpr auto top_back_left = std::uint32_t{0x8000};
        inline constexpr auto top_back_center = std::uint32_t{0x10000};
        inline constexpr auto top_back_right = std::uint32_t{0x20000};
    } // namespace channel

    struct channel_layout {
        std::uint32_t count{2};
        std::uint32_t speakers{channel::front_left | channel::front_right};

        auto operator==(const channel_layout& other) const noexcept -> bool = default;
    };

    inline constexpr auto mono = media::channel_layout{.count = 1, .speakers = channel::front_center};
    inline constexpr auto stereo = media::channel_layout{};
    inline constexpr auto surround_5_1 = media::channel_layout{.count = 6, .speakers = 0x3f};
    inline constexpr auto surround_7_1 = media::channel_layout{.count = 8, .speakers = 0x63f};

    struct sound_info {
        std::uint32_t rate{48'000};
        media::channel_layout channels{media::stereo};

        auto operator==(const sound_info& other) const noexcept -> bool = default;
    };

    struct audio_stream {
        std::string codec;
        std::vector<std::byte> config;
        media::sound_info sound;
        std::optional<std::uint8_t> depth{};
        media::time_base time_base{};
        media::ticks priming{};
        media::ticks preroll{};
        std::optional<media::ticks> duration{};
    };

    using stream = std::variant<media::video_stream, media::audio_stream>;

    struct track_info {
        media::stream stream;
        std::string name{};
        std::optional<std::string> language{};
        bool preferred{true};
    };

    struct packet {
        std::vector<std::byte> data;
        media::ticks time{};
        std::optional<media::ticks> decode_time{};
        std::optional<media::ticks> duration{};
        bool key{};
    };

    template <typename SourceType>
    concept byte_source = std::movable<SourceType> && requires(const SourceType& source, std::uint64_t offset,
                                                               std::span<std::byte> into) {
        { source.size() } -> std::same_as<std::expected<std::uint64_t, rei::error>>;
        { source.read(offset, into) } -> std::same_as<std::expected<std::size_t, rei::error>>;
    };

    class file_source {
      private:
        std::variant<std::intptr_t, std::vector<std::byte>> m_data;
        std::uint64_t m_size;

        file_source(std::intptr_t file, std::uint64_t size) noexcept;

      public:
        [[nodiscard]] static auto open(const std::filesystem::path& file)
            -> std::expected<media::file_source, rei::error>;

        explicit file_source(std::vector<std::byte> bytes) noexcept;
        file_source(const file_source& other) = delete;
        file_source(file_source&& other) noexcept;
        auto operator=(const file_source& other) -> file_source& = delete;
        auto operator=(file_source&& other) noexcept -> file_source&;
        ~file_source();

        [[nodiscard]] auto size() const -> std::expected<std::uint64_t, rei::error>;
        [[nodiscard]] auto read(std::uint64_t offset, std::span<std::byte> into) const
            -> std::expected<std::size_t, rei::error>;
    };

    template <typename SinkType>
    concept byte_sink = std::movable<SinkType> &&
                        requires(SinkType& sink, std::uint64_t offset, std::span<const std::byte> bytes) {
                            { sink.write(offset, bytes) } -> std::same_as<std::expected<void, rei::error>>;
                            { sink.sync() } -> std::same_as<std::expected<void, rei::error>>;
                        };

    class file_sink;

    namespace detail {
        [[nodiscard]] auto discarding_sink() noexcept -> media::file_sink;
    } // namespace detail

    class file_sink {
      private:
        friend auto detail::discarding_sink() noexcept -> media::file_sink;

        std::optional<std::intptr_t> m_file;

        file_sink() noexcept = default;
        explicit file_sink(std::intptr_t file) noexcept;

      public:
        [[nodiscard]] static auto create(const std::filesystem::path& file)
            -> std::expected<media::file_sink, rei::error>;

        file_sink(const file_sink& other) = delete;
        file_sink(file_sink&& other) noexcept;
        auto operator=(const file_sink& other) -> file_sink& = delete;
        auto operator=(file_sink&& other) noexcept -> file_sink&;
        ~file_sink();

        [[nodiscard]] auto write(std::uint64_t offset, std::span<const std::byte> bytes)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto sync() -> std::expected<void, rei::error>;
    };

    template <typename ReaderType>
    concept packet_reader = std::movable<ReaderType> && requires(ReaderType& reader, media::ticks time) {
        { reader.read() } -> std::same_as<std::expected<std::optional<media::packet>, rei::error>>;
        { reader.seek(time) } -> std::same_as<std::expected<void, rei::error>>;
    };

    template <typename TrackType, typename StreamType>
    concept track_reader = media::packet_reader<TrackType> && requires(const TrackType& track) {
        { track.stream() } noexcept -> std::same_as<const StreamType&>;
    };

    template <typename ContainerType>
    concept readable_container =
        std::default_initializable<ContainerType> && media::packet_reader<typename ContainerType::reader> &&
        std::copyable<typename ContainerType::file> &&
        requires(const ContainerType& container, std::span<const std::byte> head, media::file_source source,
                 const typename ContainerType::file& file, const typename ContainerType::reader& reader,
                 std::size_t track) {
            { container.name() } noexcept -> std::convertible_to<std::string_view>;
            { container.matches(head) } noexcept -> std::same_as<bool>;
            {
                container.open(std::move(source))
            } -> std::same_as<std::expected<typename ContainerType::file, rei::error>>;
            { file.tracks() } noexcept -> std::same_as<std::span<const media::track_info>>;
            { file.track(track) } -> std::same_as<std::expected<typename ContainerType::reader, rei::error>>;
            { reader.rounding() } noexcept -> std::same_as<media::ticks>;
        };

    template <typename WriterType>
    concept packet_writer = std::movable<WriterType> &&
                            requires(WriterType& writer, const media::packet& packet, std::size_t track) {
                                {
                                    writer.write(packet, track)
                                } -> std::same_as<std::expected<void, rei::error>>;
                                { writer.close() } -> std::same_as<std::expected<void, rei::error>>;
                            };

    template <typename ContainerType>
    concept writable_container =
        std::default_initializable<ContainerType> && media::packet_writer<typename ContainerType::writer> &&
        requires(const ContainerType& container, media::file_sink sink,
                 std::span<const media::track_info> tracks) {
            {
                container.create(std::move(sink), tracks)
            } -> std::same_as<std::expected<typename ContainerType::writer, rei::error>>;
        };

    template <typename DemuxerType>
    concept file_demuxer =
        std::copyable<DemuxerType> &&
        media::track_reader<typename DemuxerType::video_track, media::video_stream> &&
        media::track_reader<typename DemuxerType::audio_track, media::audio_stream> &&
        requires(const DemuxerType& demuxer, const std::filesystem::path& file) {
            { DemuxerType::open(file) } -> std::same_as<std::expected<DemuxerType, rei::error>>;
            { demuxer.tracks() } noexcept -> std::same_as<std::span<const media::track_info>>;
            { demuxer.video() } -> std::same_as<std::expected<typename DemuxerType::video_track, rei::error>>;
            { demuxer.audio() } -> std::same_as<std::expected<typename DemuxerType::audio_track, rei::error>>;
        };

    template <typename MuxerType>
    concept file_muxer =
        media::packet_writer<MuxerType> &&
        requires(MuxerType& muxer, const std::filesystem::path& file, const media::stream& stream,
                 std::span<const media::track_info> tracks, std::size_t track) {
            { MuxerType::create(file, stream) } -> std::same_as<std::expected<MuxerType, rei::error>>;
            { MuxerType::create(file, tracks) } -> std::same_as<std::expected<MuxerType, rei::error>>;
            { muxer.finish(track) } -> std::same_as<std::expected<void, rei::error>>;
            { muxer.finish(track, stream) } -> std::same_as<std::expected<void, rei::error>>;
        };

    namespace detail {
        enum class rounding : std::uint8_t { down, up, nearest };

        [[nodiscard]] auto scale(std::int64_t value, std::uint64_t multiplier, std::uint64_t divisor,
                                 detail::rounding mode) noexcept -> std::int64_t;

        class sound_clock {
          private:
            media::ticks m_rounding;
            std::uint64_t m_placed{};
            std::optional<media::ticks> m_first{};
            std::optional<media::ticks> m_step{};
            std::optional<media::ticks> m_next{};
            bool m_uneven{};

          public:
            static constexpr auto learning_packets = std::uint64_t{3};

            explicit sound_clock(media::ticks rounding) noexcept : m_rounding(rounding) {}

            [[nodiscard]] auto rounding() const noexcept -> media::ticks { return m_rounding; }
            [[nodiscard]] auto learned() const noexcept -> bool {
                return m_rounding == 0 || m_placed >= learning_packets;
            }

            auto place(const media::audio_stream& stream, media::packet& packet) -> void;
            auto lose() noexcept -> void;
        };

        class interleaver {
          private:
            struct lane {
                media::time_base base;
                bool sound;
                bool finished;
                std::deque<media::packet> waiting;
            };

            std::vector<interleaver::lane> m_lanes;
            std::size_t m_held{};

          public:
            explicit interleaver(std::span<const media::track_info> tracks);

            [[nodiscard]] auto check(std::size_t track) const -> std::expected<void, rei::error>;
            auto push(const media::packet& packet, std::size_t track) -> void;
            auto finish(std::size_t track) noexcept -> void { m_lanes[track].finished = true; }
            auto pop() -> std::optional<std::pair<media::packet, std::size_t>>;
        };

        [[nodiscard]] auto behind_tags(const media::file_source& source)
            -> std::expected<std::uint64_t, rei::error>;
        [[nodiscard]] auto read_head(const media::file_source& source)
            -> std::expected<std::vector<std::byte>, rei::error>;

        [[nodiscard]] auto no_track(std::string_view kind, std::span<const media::track_info> tracks)
            -> rei::error;
        [[nodiscard]] auto wrong_track(std::string_view kind, std::size_t track,
                                       std::span<const media::track_info> tracks) -> rei::error;
    } // namespace detail

    template <media::readable_container... ContainerTypes>
        requires(sizeof...(ContainerTypes) > 0)
    class basic_demuxer {
      private:
        using files = std::variant<typename ContainerTypes::file...>;
        using readers = std::variant<typename ContainerTypes::reader...>;

      public:
        template <typename StreamType> class basic_track {
          private:
            friend class basic_demuxer;

            readers m_reader;
            StreamType m_stream;
            detail::sound_clock m_clock;

            basic_track(readers reader, StreamType stream)
                : m_reader(std::move(reader)), m_stream(std::move(stream)),
                  m_clock(std::visit([](const auto& kept) -> media::ticks { return kept.rounding(); },
                                     m_reader)) {}

            [[nodiscard]] auto _read() -> std::expected<std::optional<media::packet>, rei::error> {
                return std::visit(
                    [](auto& reader) -> std::expected<std::optional<media::packet>, rei::error> {
                        return reader.read();
                    },
                    m_reader);
            }

            [[nodiscard]] auto _seek(media::ticks time) -> std::expected<void, rei::error> {
                return std::visit(
                    [&](auto& reader) -> std::expected<void, rei::error> { return reader.seek(time); },
                    m_reader);
            }

          public:
            [[nodiscard]] auto stream() const noexcept -> const StreamType& { return m_stream; }

            [[nodiscard]] auto read() -> std::expected<std::optional<media::packet>, rei::error> {
                auto packet = _read();
                if constexpr (std::same_as<StreamType, media::audio_stream>) {
                    if (packet && *packet) {
                        m_clock.place(m_stream, **packet);
                    }
                }

                return packet;
            }

            [[nodiscard]] auto seek(media::ticks time) -> std::expected<void, rei::error> {
                if constexpr (std::same_as<StreamType, media::audio_stream>) {
                    constexpr auto earliest = std::numeric_limits<media::ticks>::min();
                    if (!m_clock.learned()) {
                        m_clock = detail::sound_clock{m_clock.rounding()};
                        if (auto sought = _seek(earliest); !sought) {
                            return sought;
                        }

                        for (auto i = std::uint64_t{0}; i < detail::sound_clock::learning_packets; i++) {
                            static_cast<void>(read());
                        }
                    }

                    m_clock.lose();
                    const auto early = m_stream.preroll + m_clock.rounding();
                    return _seek(time < earliest + early ? earliest : time - early);
                } else {
                    return _seek(time);
                }
            }
        };

        using video_track = basic_track<media::video_stream>;
        using audio_track = basic_track<media::audio_stream>;

      private:
        files m_file;
        std::string m_format;

        basic_demuxer(files file, std::string_view format) : m_file(std::move(file)), m_format(format) {}

        template <std::size_t index>
        [[nodiscard]] static auto _open(media::file_source source, std::span<const std::byte> head)
            -> std::expected<basic_demuxer, rei::error> {
            using container_type = std::tuple_element_t<index, std::tuple<ContainerTypes...>>;

            const auto container = container_type{};
            if (!container.matches(head)) {
                if constexpr (index + 1 < sizeof...(ContainerTypes)) {
                    return _open<index + 1>(std::move(source), head);
                } else {
                    return std::unexpected(
                        detail::unrecognized({std::string_view{ContainerTypes{}.name()}...}));
                }
            }

            return container.open(std::move(source))
                .transform([&](container_type::file file) -> basic_demuxer {
                    return {files{std::in_place_index<index>, std::move(file)}, container.name()};
                });
        }

        template <std::size_t index = 0>
        [[nodiscard]] auto _reader(std::size_t track) const -> std::expected<readers, rei::error> {
            if constexpr (index + 1 < sizeof...(ContainerTypes)) {
                if (m_file.index() != index) {
                    return _reader<index + 1>(track);
                }
            }

            return std::get<index>(m_file).track(track).transform([](auto reader) -> readers {
                return readers{std::in_place_index<index>, std::move(reader)};
            });
        }

        template <typename StreamType>
        [[nodiscard]] auto _track(std::size_t track, std::string_view kind) const
            -> std::expected<basic_track<StreamType>, rei::error> {
            const auto all = tracks();
            if (track >= all.size() || !std::holds_alternative<StreamType>(all[track].stream)) {
                return std::unexpected(detail::wrong_track(kind, track, all));
            }

            return _reader(track).transform([&](readers reader) -> basic_track<StreamType> {
                return {std::move(reader), std::get<StreamType>(all[track].stream)};
            });
        }

        template <typename StreamType>
        [[nodiscard]] auto _preferred(std::string_view kind) const
            -> std::expected<basic_track<StreamType>, rei::error> {
            const auto all = tracks();
            auto failure = std::optional<rei::error>{};
            for (const auto preferred : {true, false}) {
                for (auto i = 0uz; i < all.size(); i++) {
                    if (all[i].preferred != preferred || !std::holds_alternative<StreamType>(all[i].stream)) {
                        continue;
                    }

                    auto opened = _track<StreamType>(i, kind);
                    if (opened) {
                        return opened;
                    }
                    if (!failure) {
                        failure = std::move(opened).error();
                    }
                }
            }

            return std::unexpected(failure ? *std::move(failure) : detail::no_track(kind, all));
        }

      public:
        [[nodiscard]] static auto open(media::file_source source)
            -> std::expected<basic_demuxer, rei::error> {
            return detail::read_head(source).and_then(
                [&](const std::vector<std::byte>& head) -> std::expected<basic_demuxer, rei::error> {
                    return _open<0>(std::move(source), head);
                });
        }

        [[nodiscard]] static auto open(const std::filesystem::path& file)
            -> std::expected<basic_demuxer, rei::error> {
            auto source = media::file_source::open(file);
            if (!source) {
                return std::unexpected(std::move(source).error());
            }

            return open(*std::move(source)).transform_error([&](const rei::error& error) -> rei::error {
                return detail::in_file(error, file);
            });
        }

        [[nodiscard]] auto format() const noexcept -> std::string_view { return m_format; }

        [[nodiscard]] auto tracks() const noexcept -> std::span<const media::track_info> {
            return std::visit(
                [](const auto& file) noexcept -> std::span<const media::track_info> { return file.tracks(); },
                m_file);
        }

        [[nodiscard]] auto video() const -> std::expected<video_track, rei::error> {
            return _preferred<media::video_stream>("video");
        }

        [[nodiscard]] auto video(std::size_t track) const -> std::expected<video_track, rei::error> {
            return _track<media::video_stream>(track, "video");
        }

        [[nodiscard]] auto audio() const -> std::expected<audio_track, rei::error> {
            return _preferred<media::audio_stream>("audio");
        }

        [[nodiscard]] auto audio(std::size_t track) const -> std::expected<audio_track, rei::error> {
            return _track<media::audio_stream>(track, "audio");
        }
    };

    template <media::writable_container ContainerType> class basic_muxer {
      private:
        using writer = ContainerType::writer;

        writer m_writer;
        detail::interleaver m_order;
        std::vector<std::optional<media::stream>> m_final;
        bool m_closed{};

        basic_muxer(writer created, std::span<const media::track_info> tracks)
            : m_writer(std::move(created)), m_order(tracks), m_final(tracks.size()) {}

        [[nodiscard]] auto _drain() -> std::expected<void, rei::error> {
            while (const auto next = m_order.pop()) {
                if (auto written = m_writer.write(next->first, next->second); !written) {
                    return written;
                }
            }

            return {};
        }

      public:
        [[nodiscard]] static auto create(const std::filesystem::path& file,
                                         std::span<const media::track_info> tracks)
            -> std::expected<basic_muxer, rei::error> {
            const auto container = ContainerType{};
            if (const auto checked = container.create(detail::discarding_sink(), tracks); !checked) {
                return std::unexpected(detail::in_file(checked.error(), file));
            }

            auto sink = media::file_sink::create(file);
            if (!sink) {
                return std::unexpected(std::move(sink).error());
            }

            return container.create(std::move(*sink), tracks)
                .transform([&](writer created) -> basic_muxer { return {std::move(created), tracks}; })
                .transform_error(
                    [&](const rei::error& error) -> rei::error { return detail::in_file(error, file); });
        }

        [[nodiscard]] static auto create(const std::filesystem::path& file, const media::stream& stream)
            -> std::expected<basic_muxer, rei::error> {
            const auto track = media::track_info{.stream = stream};
            return create(file, std::span{&track, 1});
        }

        [[nodiscard]] auto write(const media::packet& packet, std::size_t track = 0)
            -> std::expected<void, rei::error> {
            if (m_closed) {
                return m_writer.write(packet, track);
            }
            if (auto checked = m_order.check(track); !checked) {
                return checked;
            }
            if (m_final.size() == 1) {
                return m_writer.write(packet, track);
            }

            m_order.push(packet, track);
            return _drain();
        }

        [[nodiscard]] auto finish(std::size_t track) -> std::expected<void, rei::error> {
            return m_order.check(track).and_then([&] -> std::expected<void, rei::error> {
                m_order.finish(track);
                return _drain();
            });
        }

        [[nodiscard]] auto finish(std::size_t track, const media::stream& stream)
            -> std::expected<void, rei::error> {
            return m_order.check(track).and_then([&] -> std::expected<void, rei::error> {
                m_final[track] = stream;
                return finish(track);
            });
        }

        [[nodiscard]] auto close() -> std::expected<void, rei::error> {
            if (m_closed) {
                return m_writer.close();
            }

            m_closed = true;
            for (auto i = 0uz; i < m_final.size(); i++) {
                m_order.finish(i);
            }

            auto drained = _drain();
            if constexpr (requires(const media::stream& stream, std::size_t track) {
                              { m_writer.describe(track, stream) } -> std::same_as<void>;
                          }) {
                for (auto i = 0uz; i < m_final.size(); i++) {
                    if (m_final[i]) {
                        m_writer.describe(i, *m_final[i]);
                    }
                }
            }

            auto closed = m_writer.close();
            return drained ? std::move(closed) : std::move(drained);
        }
    };
} // namespace rei::media

template <> struct std::formatter<rei::media::matrix> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::range> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::chroma_siting> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::frame_format> : rei::core::detail::enum_formatter {};
