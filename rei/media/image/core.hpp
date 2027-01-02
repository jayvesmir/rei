#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"

namespace rei::media {
    enum class pixel_format : std::uint8_t {
        gray8,
        gray_alpha8,
        rgb8,
        rgba8,
        bgra8,
        gray16,
        gray_alpha16,
        rgb16,
        rgba16,
    };

    [[nodiscard]] auto to_string(media::pixel_format format) noexcept -> std::string_view;

    enum class primaries : std::uint8_t {
        bt709 = 1,
        unspecified = 2,
        bt601 = 6,
        bt2020 = 9,
        dci_p3 = 11,
        display_p3 = 12,
    };

    enum class transfer : std::uint8_t {
        bt709 = 1,
        unspecified = 2,
        gamma22 = 4,
        linear = 8,
        srgb = 13,
        pq = 16,
        hlg = 18,
    };

    struct color_space {
        media::primaries primaries{media::primaries::bt709};
        media::transfer transfer{media::transfer::srgb};

        auto operator==(const color_space& other) const noexcept -> bool = default;
    };

    inline constexpr auto srgb = media::color_space{};
    inline constexpr auto linear_srgb = media::color_space{.transfer = media::transfer::linear};
    inline constexpr auto display_p3 = media::color_space{.primaries = media::primaries::display_p3};
    inline constexpr auto rec2020_pq =
        media::color_space{.primaries = media::primaries::bt2020, .transfer = media::transfer::pq};

    struct chromaticity {
        double x{};
        double y{};

        auto operator==(const chromaticity& other) const noexcept -> bool = default;
    };

    struct mastering_display {
        media::chromaticity red;
        media::chromaticity green;
        media::chromaticity blue;
        media::chromaticity white;
        double max_luminance{};
        double min_luminance{};

        auto operator==(const mastering_display& other) const noexcept -> bool = default;
    };

    struct content_light_level {
        std::uint16_t max_content{};
        std::uint16_t max_frame_average{};

        auto operator==(const content_light_level& other) const noexcept -> bool = default;
    };

    enum class alpha_mode : std::uint8_t { straight, premultiplied };
    enum class chroma : std::uint8_t { yuv444, yuv422, yuv420 };

    enum class orientation : std::uint8_t {
        upright = 1,
        mirrored,
        rotated_180,
        flipped,
        transposed,
        rotated_90,
        transversed,
        rotated_270,
    };

    struct image_info {
        std::uint32_t width{};
        std::uint32_t height{};
        media::pixel_format format{media::pixel_format::rgba8};
        media::color_space color{};
        media::alpha_mode alpha{media::alpha_mode::straight};

        [[nodiscard]] auto row_bytes() const noexcept -> std::size_t;
        [[nodiscard]] auto size_bytes() const noexcept -> std::size_t;
    };

    struct const_pixels {
        media::image_info info;
        std::span<const std::byte> data;
        std::optional<std::size_t> stride{};
        std::span<const std::byte> icc{};
    };

    struct pixels {
        media::image_info info;
        std::span<std::byte> data;
        std::optional<std::size_t> stride{};

        operator media::const_pixels() const noexcept {
            return {.info = info, .data = data, .stride = stride};
        }
    };

    struct decode_options {
        std::optional<media::pixel_format> storage{};
        media::alpha_mode alpha{media::alpha_mode::straight};
        bool orient{true};
        std::optional<std::uint64_t> max_pixels{std::uint64_t{1} << 28};
        std::optional<std::uint32_t> max_scans{100};
    };

    struct image_metadata {
        std::uint8_t depth{8};
        media::orientation orientation{media::orientation::upright};
        std::span<const std::byte> icc{};
        std::span<const std::byte> exif{};
    };

    template <typename DecoderType>
    concept format_decoder =
        std::movable<DecoderType> &&
        requires(DecoderType& decoder, const DecoderType& described, media::pixels destination) {
            { described.info() } noexcept -> std::same_as<const media::image_info&>;
            { decoder.read(destination) } -> std::same_as<std::expected<void, rei::error>>;
        };

    template <typename FormatType>
    concept readable_image_format =
        std::default_initializable<FormatType> && media::format_decoder<typename FormatType::decoder> &&
        requires(const FormatType& format, std::span<const std::byte> data,
                 const media::decode_options& options) {
            { format.name() } noexcept -> std::convertible_to<std::string_view>;
            { format.matches(data) } noexcept -> std::same_as<bool>;
            {
                format.open(data, options)
            } -> std::same_as<std::expected<typename FormatType::decoder, rei::error>>;
        };

    template <typename FormatType>
    concept writable_image_format = std::default_initializable<FormatType> &&
                                    requires(const FormatType& format, media::const_pixels source) {
                                        { format.name() } noexcept -> std::convertible_to<std::string_view>;
                                        {
                                            format.extensions()
                                        } noexcept -> std::convertible_to<std::span<const std::string_view>>;
                                        {
                                            format.encode(source)
                                        } -> std::same_as<std::expected<std::vector<std::byte>, rei::error>>;
                                    };

    namespace detail {
        template <typename EncodingType> inline constexpr bool is_format_choice = false;

        template <media::writable_image_format... FormatTypes>
        inline constexpr bool is_format_choice<std::variant<FormatTypes...>> = true;

        struct layout {
            std::uint8_t channels;
            std::uint8_t sample_bytes;
            bool color;
            bool alpha;
            bool bgr;
        };

        struct read_plan {
            media::pixels target;
            std::optional<std::vector<std::byte>> temporary;
        };

        [[nodiscard]] auto layout_of(media::pixel_format format) noexcept -> detail::layout;
        [[nodiscard]] auto check(const media::const_pixels& view, std::string_view role)
            -> std::expected<void, rei::error>;

        [[nodiscard]] auto read_file(const std::filesystem::path& file)
            -> std::expected<std::vector<std::byte>, rei::error>;
        [[nodiscard]] auto write_file(const std::filesystem::path& file, std::span<const std::byte> data)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto has_extension(const std::filesystem::path& file,
                                         std::span<const std::string_view> extensions) -> bool;
        [[nodiscard]] auto in_file(const rei::error& error, const std::filesystem::path& file) -> rei::error;
        [[nodiscard]] auto unrecognized(std::initializer_list<std::string_view> formats) -> rei::error;
        [[nodiscard]] auto unknown_extension(const std::filesystem::path& file,
                                             std::initializer_list<std::string_view> formats) -> rei::error;

        [[nodiscard]] auto described(const media::image_info& stored, media::orientation orientation,
                                     std::optional<std::uint64_t> max_pixels)
            -> std::expected<media::image_info, rei::error>;
        [[nodiscard]] auto plan(const media::image_info& stored, media::orientation orientation,
                                const media::pixels& destination, bool accepted)
            -> std::expected<detail::read_plan, rei::error>;
        auto finish(const detail::read_plan& plan, media::orientation orientation,
                    const media::pixels& destination) noexcept -> void;
    } // namespace detail

    template <typename EncodingType>
    concept image_encoding =
        media::writable_image_format<EncodingType> || detail::is_format_choice<EncodingType>;

    template <media::readable_image_format... FormatTypes>
        requires(sizeof...(FormatTypes) > 0)
    class basic_image_decoder {
      private:
        using decoders = std::variant<typename FormatTypes::decoder...>;

        std::vector<std::byte> m_file;
        decoders m_decoder;
        std::string m_format;
        media::image_info m_info;
        media::orientation m_orientation;

        basic_image_decoder(std::vector<std::byte> file, decoders decoder, std::string_view format,
                            const media::image_info& info, media::orientation orientation)
            : m_file(std::move(file)), m_decoder(std::move(decoder)), m_format(format), m_info(info),
              m_orientation(orientation) {}

        template <typename DecoderType>
        static auto _metadata(const DecoderType& decoder) noexcept -> media::image_metadata {
            if constexpr (requires(const DecoderType& described) { described.metadata(); }) {
                return decoder.metadata();
            } else {
                return {};
            }
        }

        template <typename DecoderType>
        static auto _accepts(const DecoderType& decoder, const media::image_info& wanted) noexcept -> bool {
            if constexpr (requires(const DecoderType& described, media::pixel_format format,
                                   media::alpha_mode alpha) { described.accepts(format, alpha); }) {
                return decoder.accepts(wanted.format, wanted.alpha);
            } else {
                return false;
            }
        }

        template <std::size_t index>
        [[nodiscard]] static auto _open(std::vector<std::byte> file, std::span<const std::byte> data,
                                        const media::decode_options& options)
            -> std::expected<basic_image_decoder, rei::error> {
            using format_type = std::tuple_element_t<index, std::tuple<FormatTypes...>>;

            const auto format = format_type{};
            if (!format.matches(data)) {
                if constexpr (index + 1 < sizeof...(FormatTypes)) {
                    return _open<index + 1>(std::move(file), data, options);
                } else {
                    return std::unexpected(detail::unrecognized({std::string_view{FormatTypes{}.name()}...}));
                }
            }

            auto decoder = format.open(data, options);
            if (!decoder) {
                return std::unexpected(std::move(decoder).error());
            }

            const auto orientation =
                options.orient ? _metadata(*decoder).orientation : media::orientation::upright;
            return detail::described(decoder->info(), orientation, options.max_pixels)
                .transform([&](const media::image_info& info) -> basic_image_decoder {
                    auto held = decoders{std::in_place_index<index>, std::move(*decoder)};
                    return {std::move(file), std::move(held), format.name(), info, orientation};
                });
        }

      public:
        [[nodiscard]] static auto open(const std::filesystem::path& file,
                                       const media::decode_options& options = {})
            -> std::expected<basic_image_decoder, rei::error> {
            return detail::read_file(file).and_then(
                [&](std::vector<std::byte> bytes) -> std::expected<basic_image_decoder, rei::error> {
                    const auto data = std::span<const std::byte>{bytes};
                    return _open<0>(std::move(bytes), data, options)
                        .transform_error([&](const rei::error& error) -> rei::error {
                            return detail::in_file(error, file);
                        });
                });
        }

        [[nodiscard]] static auto make(std::span<const std::byte> data,
                                       const media::decode_options& options = {})
            -> std::expected<basic_image_decoder, rei::error> {
            return _open<0>({}, data, options);
        }

        [[nodiscard]] static auto make(std::vector<std::byte>&& data,
                                       const media::decode_options& options = {})
            -> std::expected<basic_image_decoder, rei::error> = delete;

        basic_image_decoder(const basic_image_decoder& other) = delete;
        basic_image_decoder(basic_image_decoder&& other) noexcept = default;
        auto operator=(const basic_image_decoder& other) -> basic_image_decoder& = delete;
        auto operator=(basic_image_decoder&& other) noexcept -> basic_image_decoder& = default;
        ~basic_image_decoder() = default;

        [[nodiscard]] auto format() const noexcept -> std::string_view { return m_format; }
        [[nodiscard]] auto info() const noexcept -> const media::image_info& { return m_info; }

        [[nodiscard]] auto metadata() const noexcept -> media::image_metadata {
            return std::visit([](const auto& decoder) -> media::image_metadata { return _metadata(decoder); },
                              m_decoder);
        }

        [[nodiscard]] auto read(media::pixels destination) -> std::expected<void, rei::error> {
            return std::visit(
                [&](auto& decoder) -> std::expected<void, rei::error> {
                    const auto plan = detail::plan(decoder.info(), m_orientation, destination,
                                                   _accepts(decoder, destination.info));
                    if (!plan) {
                        return std::unexpected(plan.error());
                    }
                    if (auto read = decoder.read(plan->target); !read) {
                        return read;
                    }

                    detail::finish(*plan, m_orientation, destination);
                    return {};
                },
                m_decoder);
        }
    };

    [[nodiscard]] auto convert(media::const_pixels source, media::pixels destination)
        -> std::expected<void, rei::error>;

    template <media::image_encoding EncodingType>
    [[nodiscard]] auto encode(media::const_pixels source, const EncodingType& encoding)
        -> std::expected<std::vector<std::byte>, rei::error> {
        if constexpr (media::writable_image_format<EncodingType>) {
            return encoding.encode(source);
        } else {
            return std::visit(
                [&](const auto& format) -> std::expected<std::vector<std::byte>, rei::error> {
                    return format.encode(source);
                },
                encoding);
        }
    }

    template <media::image_encoding EncodingType>
    [[nodiscard]] auto save(media::const_pixels source, const std::filesystem::path& file,
                            const EncodingType& encoding) -> std::expected<void, rei::error> {
        const auto encoded = media::encode(source, encoding);
        if (!encoded) {
            return std::unexpected(detail::in_file(encoded.error(), file));
        }

        return detail::write_file(file, *encoded);
    }

    [[nodiscard]] auto save(media::const_pixels source, const std::filesystem::path& file)
        -> std::expected<void, rei::error>;

    template <media::writable_image_format... FormatTypes>
        requires(sizeof...(FormatTypes) > 0)
    [[nodiscard]] auto save(media::const_pixels source, const std::filesystem::path& file)
        -> std::expected<void, rei::error> {
        auto saved = std::optional<std::expected<void, rei::error>>{};

        const auto attempt = [&](const auto& format) -> bool {
            if (!detail::has_extension(file, format.extensions())) {
                return false;
            }

            saved = media::save(source, file, format);
            return true;
        };

        if (!(attempt(FormatTypes{}) || ...)) {
            return std::unexpected(
                detail::unknown_extension(file, {std::string_view{FormatTypes{}.name()}...}));
        }

        return *std::move(saved);
    }

    class image {
      private:
        media::image_info m_info;
        std::vector<std::byte> m_data;
        std::vector<std::byte> m_icc;

        image(const media::image_info& info, std::vector<std::byte> data) noexcept;

        template <typename DecoderType>
        [[nodiscard]] static auto _read(DecoderType& decoder, const media::decode_options& options)
            -> std::expected<media::image, rei::error> {
            auto info = decoder.info();
            info.format = options.storage.value_or(info.format);
            info.alpha = options.alpha;

            auto made = image::make(info);
            if (!made) {
                return made;
            }

            made->icc(decoder.metadata().icc | std::ranges::to<std::vector>());
            return decoder.read(made->pixels()).transform([&] -> media::image { return std::move(*made); });
        }

      public:
        [[nodiscard]] static auto make(const media::image_info& info)
            -> std::expected<media::image, rei::error>;

        image(const image& other) = default;
        image(image&& other) noexcept;
        auto operator=(const image& other) -> image& = default;
        auto operator=(image&& other) noexcept -> image&;
        ~image() = default;

        [[nodiscard]] static auto load(const std::filesystem::path& file,
                                       const media::decode_options& options = {})
            -> std::expected<media::image, rei::error>;
        [[nodiscard]] static auto decode(std::span<const std::byte> data,
                                         const media::decode_options& options = {})
            -> std::expected<media::image, rei::error>;

        template <media::readable_image_format... FormatTypes>
            requires(sizeof...(FormatTypes) > 0)
        [[nodiscard]] static auto load(const std::filesystem::path& file,
                                       const media::decode_options& options = {})
            -> std::expected<media::image, rei::error> {
            return detail::read_file(file).and_then(
                [&](const std::vector<std::byte>& bytes) -> std::expected<media::image, rei::error> {
                    return image::decode<FormatTypes...>(bytes, options)
                        .transform_error([&](const rei::error& error) -> rei::error {
                            return detail::in_file(error, file);
                        });
                });
        }

        template <media::readable_image_format... FormatTypes>
            requires(sizeof...(FormatTypes) > 0)
        [[nodiscard]] static auto decode(std::span<const std::byte> data,
                                         const media::decode_options& options = {})
            -> std::expected<media::image, rei::error> {
            return media::basic_image_decoder<FormatTypes...>::make(data, options)
                .and_then([&](media::basic_image_decoder<FormatTypes...> decoder)
                              -> std::expected<media::image, rei::error> { return _read(decoder, options); });
        }

        [[nodiscard]] auto save(const std::filesystem::path& file) const -> std::expected<void, rei::error>;

        template <media::writable_image_format... FormatTypes>
            requires(sizeof...(FormatTypes) > 0)
        [[nodiscard]] auto save(const std::filesystem::path& file) const -> std::expected<void, rei::error> {
            return media::save<FormatTypes...>(*this, file);
        }

        template <media::image_encoding EncodingType>
        [[nodiscard]] auto save(const std::filesystem::path& file, const EncodingType& encoding) const
            -> std::expected<void, rei::error> {
            return media::save(*this, file, encoding);
        }

        template <media::image_encoding EncodingType>
        [[nodiscard]] auto encode(const EncodingType& encoding) const
            -> std::expected<std::vector<std::byte>, rei::error> {
            return media::encode(*this, encoding);
        }

        [[nodiscard]] auto convert(media::pixel_format format) const -> media::image;

        operator media::const_pixels() const noexcept;

        [[nodiscard]] auto pixels() noexcept -> media::pixels;
        [[nodiscard]] auto pixels() const noexcept -> media::const_pixels;
        [[nodiscard]] auto info() const noexcept -> const media::image_info&;
        [[nodiscard]] auto width() const noexcept -> std::uint32_t;
        [[nodiscard]] auto height() const noexcept -> std::uint32_t;
        [[nodiscard]] auto format() const noexcept -> media::pixel_format;
        [[nodiscard]] auto bytes() noexcept -> std::span<std::byte>;
        [[nodiscard]] auto bytes() const noexcept -> std::span<const std::byte>;

        [[nodiscard]] auto color() const noexcept -> media::color_space;
        auto color(media::color_space color) noexcept -> void;
        [[nodiscard]] auto icc() const noexcept -> std::span<const std::byte>;
        auto icc(std::vector<std::byte> profile) noexcept -> void;
    };
} // namespace rei::media

template <> struct std::formatter<rei::media::pixel_format> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::primaries> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::transfer> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::alpha_mode> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::chroma> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::media::orientation> : rei::core::detail::enum_formatter {};
