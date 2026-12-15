#pragma once

#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"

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
        std::optional<media::ticks> duration{};
        std::optional<media::mastering_display> mastering{};
        std::optional<media::content_light_level> light_level{};
    };

    struct packet {
        std::vector<std::byte> data;
        media::ticks time{};
        std::optional<media::ticks> decode_time{};
        std::optional<media::ticks> duration{};
        bool key{};
    };

    template <typename SourceType>
    concept byte_source = std::movable<SourceType> &&
                          requires(SourceType& source, std::uint64_t offset, std::span<std::byte> into) {
                              { source.size() } -> std::same_as<std::expected<std::uint64_t, rei::error>>;
                              {
                                  source.read(offset, into)
                              } -> std::same_as<std::expected<std::size_t, rei::error>>;
                          };

    class file_source {
      private:
        std::ifstream m_file;
        std::uint64_t m_size;

        file_source(std::ifstream file, std::uint64_t size) noexcept;

      public:
        static auto open(const std::filesystem::path& file) -> std::expected<media::file_source, rei::error>;

        auto size() -> std::expected<std::uint64_t, rei::error>;
        auto read(std::uint64_t offset, std::span<std::byte> into) -> std::expected<std::size_t, rei::error>;
    };

    template <typename SinkType>
    concept byte_sink = std::movable<SinkType> &&
                        requires(SinkType& sink, std::uint64_t offset, std::span<const std::byte> bytes) {
                            { sink.write(offset, bytes) } -> std::same_as<std::expected<void, rei::error>>;
                            { sink.sync() } -> std::same_as<std::expected<void, rei::error>>;
                        };

    class file_sink {
      private:
        std::optional<std::intptr_t> m_file;

        explicit file_sink(std::intptr_t file) noexcept;

      public:
        static auto create(const std::filesystem::path& file) -> std::expected<media::file_sink, rei::error>;

        file_sink(const file_sink& other) = delete;
        file_sink(file_sink&& other) noexcept;
        auto operator=(const file_sink& other) -> file_sink& = delete;
        auto operator=(file_sink&& other) noexcept -> file_sink&;
        ~file_sink();

        auto write(std::uint64_t offset, std::span<const std::byte> bytes) -> std::expected<void, rei::error>;
        auto sync() -> std::expected<void, rei::error>;
    };

    template <typename ReaderType>
    concept track_reader = std::movable<ReaderType> && requires(ReaderType& reader, media::ticks time) {
        { std::as_const(reader).video() } noexcept -> std::same_as<const media::video_stream&>;
        { reader.read() } -> std::same_as<std::expected<std::optional<media::packet>, rei::error>>;
        { reader.seek(time) } -> std::same_as<std::expected<void, rei::error>>;
    };

    template <typename DemuxerType>
    concept file_demuxer = media::track_reader<DemuxerType> && requires(const std::filesystem::path& file) {
        { DemuxerType::open(file) } -> std::same_as<std::expected<DemuxerType, rei::error>>;
    };

    template <typename ContainerType>
    concept readable_container =
        std::default_initializable<ContainerType> && media::track_reader<typename ContainerType::reader> &&
        requires(const ContainerType& container, std::span<const std::byte> head, media::file_source source) {
            { container.name() } noexcept -> std::convertible_to<std::string_view>;
            { container.matches(head) } noexcept -> std::same_as<bool>;
            {
                container.open(std::move(source))
            } -> std::same_as<std::expected<typename ContainerType::reader, rei::error>>;
        };

    template <typename WriterType>
    concept track_writer =
        std::movable<WriterType> && requires(WriterType& writer, const media::packet& packet) {
            { writer.write(packet) } -> std::same_as<std::expected<void, rei::error>>;
            { writer.close() } -> std::same_as<std::expected<void, rei::error>>;
        };

    template <typename MuxerType>
    concept file_muxer = media::track_writer<MuxerType> &&
                         requires(const std::filesystem::path& file, const media::video_stream& stream) {
                             {
                                 MuxerType::create(file, stream)
                             } -> std::same_as<std::expected<MuxerType, rei::error>>;
                         };

    template <typename ContainerType>
    concept writable_container =
        std::default_initializable<ContainerType> && media::track_writer<typename ContainerType::writer> &&
        requires(const ContainerType& container, media::file_sink sink, const media::video_stream& stream) {
            {
                container.create(std::move(sink), stream)
            } -> std::same_as<std::expected<typename ContainerType::writer, rei::error>>;
        };

    struct frame_plane {
        std::span<const std::byte> data;
        std::size_t stride{};
    };

    class frame {
      private:
        media::frame_info m_info;
        media::ticks m_time{};
        media::orientation m_orientation{media::orientation::upright};
        std::vector<std::byte> m_data;

        frame(const media::frame_info& info, media::ticks time, media::orientation orientation,
              std::vector<std::byte> data) noexcept;

      public:
        static auto make(const media::frame_info& info, media::ticks time = {},
                         media::orientation orientation = media::orientation::upright)
            -> std::expected<media::frame, rei::error>;

        frame(const frame& other) = default;
        frame(frame&& other) noexcept;
        auto operator=(const frame& other) -> frame& = default;
        auto operator=(frame&& other) noexcept -> frame&;
        ~frame() = default;

        [[nodiscard]] auto info() const noexcept -> const media::frame_info&;
        [[nodiscard]] auto time() const noexcept -> media::ticks;
        [[nodiscard]] auto orientation() const noexcept -> media::orientation;
        [[nodiscard]] auto luma() const noexcept -> media::frame_plane;
        [[nodiscard]] auto chroma() const noexcept -> media::frame_plane;
        [[nodiscard]] auto bytes() noexcept -> std::span<std::byte>;

        [[nodiscard]] auto to_image(media::pixel_format format) const
            -> std::expected<media::image, rei::error>;
    };

    auto convert(const media::frame& source, media::pixels destination) -> std::expected<void, rei::error>;

    namespace detail {
        enum class rounding : std::uint8_t { down, up, nearest };

        [[nodiscard]] auto yuv_planes(const media::frame_info& info) noexcept -> yuv::planes;
        [[nodiscard]] auto scale(std::int64_t value, std::uint64_t multiplier, std::uint64_t divisor,
                                 detail::rounding mode) noexcept -> std::int64_t;
    } // namespace detail

    template <typename CodecType>
    concept video_codec = std::default_initializable<CodecType> &&
                          requires(const CodecType& codec, const media::video_stream& stream) {
                              { codec.name() } noexcept -> std::convertible_to<std::string_view>;
                              { codec.matches(stream) } noexcept -> std::same_as<bool>;
                              typename CodecType::decoder;
                          };

    template <typename CodecType>
    concept repeating_codec =
        media::video_codec<CodecType> && requires(typename CodecType::encoder& encoder) {
            { encoder.repeat() } -> std::same_as<std::expected<media::packet, rei::error>>;
        };

    template <media::readable_container... ContainerTypes>
        requires(sizeof...(ContainerTypes) > 0)
    class basic_demuxer {
      private:
        using readers = std::variant<typename ContainerTypes::reader...>;

        readers m_reader;
        std::string m_format;

        basic_demuxer(readers reader, std::string_view format)
            : m_reader(std::move(reader)), m_format(format) {}

        template <std::size_t index>
        static auto _open(media::file_source source, std::span<const std::byte> head)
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
                .transform([&](container_type::reader reader) -> basic_demuxer {
                    return {readers{std::in_place_index<index>, std::move(reader)}, container.name()};
                });
        }

      public:
        static auto open(const std::filesystem::path& file) -> std::expected<basic_demuxer, rei::error> {
            auto source = media::file_source::open(file);
            if (!source) {
                return std::unexpected(std::move(source).error());
            }

            auto head = std::array<std::byte, 64>{};
            return source->read(0, head)
                .and_then([&](std::size_t count) -> std::expected<basic_demuxer, rei::error> {
                    return _open<0>(std::move(*source), std::span{head}.first(count));
                })
                .transform_error(
                    [&](const rei::error& error) -> rei::error { return detail::in_file(error, file); });
        }

        [[nodiscard]] auto format() const noexcept -> std::string_view { return m_format; }

        [[nodiscard]] auto video() const noexcept -> const media::video_stream& {
            return std::visit(
                [](const auto& reader) noexcept -> const media::video_stream& { return reader.video(); },
                m_reader);
        }

        auto read() -> std::expected<std::optional<media::packet>, rei::error> {
            return std::visit(
                [](auto& reader) -> std::expected<std::optional<media::packet>, rei::error> {
                    return reader.read();
                },
                m_reader);
        }

        auto seek(media::ticks time) -> std::expected<void, rei::error> {
            return std::visit(
                [&](auto& reader) -> std::expected<void, rei::error> { return reader.seek(time); }, m_reader);
        }
    };

    template <media::writable_container ContainerType> class basic_muxer {
      private:
        using writer = ContainerType::writer;

        writer m_writer;

        explicit basic_muxer(writer created) : m_writer(std::move(created)) {}

      public:
        static auto create(const std::filesystem::path& file, const media::video_stream& stream)
            -> std::expected<basic_muxer, rei::error> {
            auto sink = media::file_sink::create(file);
            if (!sink) {
                return std::unexpected(std::move(sink).error());
            }

            const auto container = ContainerType{};
            return container.create(std::move(*sink), stream)
                .transform([](writer created) -> basic_muxer { return basic_muxer{std::move(created)}; })
                .transform_error(
                    [&](const rei::error& error) -> rei::error { return detail::in_file(error, file); });
        }

        auto write(const media::packet& packet) -> std::expected<void, rei::error> {
            return m_writer.write(packet);
        }

        auto close() -> std::expected<void, rei::error> { return m_writer.close(); }
    };
} // namespace rei::media
