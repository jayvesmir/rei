#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "rei/media/detail/targets.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/yuv.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rei/media/image/yuv.cpp"
#include "hwy/foreach_target.h"

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace rei::media::yuv::HWY_NAMESPACE {
    namespace {
        namespace portable = hwy::HWY_NAMESPACE;

        using floats = portable::ScalableTag<float>;
        using integers = portable::RebindToSigned<floats>;
        using doubles = portable::Repartition<double, floats>;
        using vector = portable::VFromD<floats>;
        using whole_vector = portable::VFromD<integers>;

        template <typename OutputType> using stored_tag = portable::Repartition<OutputType, floats>;

        struct kernel {
            yuv::coefficients weights;
            float maximum;
            float top;
            bool color;
            bool reweighs;
            bool premultiplies;
            detail::layout output;
        };

        template <typename SampleType> struct row_inputs {
            std::span<const SampleType> luma;
            std::span<const SampleType> alpha;
            std::span<const SampleType> blue_samples;
            std::span<const SampleType> red_samples;
            std::span<const float> blue_sums;
            std::span<const float> red_sums;
        };

        auto kernel_of(const yuv::planes& source, const media::pixels& destination) noexcept -> kernel {
            const auto stored = source.high_bits ? static_cast<float>(1U << (16 - source.depth)) : 1.0f;
            const auto maximum = static_cast<float>((1U << source.depth) - 1) * stored;
            const auto output = detail::layout_of(destination.info.format);

            return {
                .weights = yuv::coefficients_of(source),
                .maximum = maximum,
                .top = output.sample_bytes == 2 ? 65535.0f : 255.0f,
                .color = output.color && source.layout != yuv::layout::monochrome,
                .reweighs = output.alpha && source.alpha && source.alpha_mode != destination.info.alpha,
                .premultiplies = destination.info.alpha == media::alpha_mode::premultiplied,
                .output = output,
            };
        }

        template <typename SampleType>
        auto samples_of(const yuv::plane& plane, std::size_t row, std::size_t count) noexcept
            -> std::span<const SampleType> {
            return std::span{
                reinterpret_cast<const SampleType*>(plane.data.subspan(row * plane.stride).data()),
                count,
            };
        }

        HWY_ATTR auto reweighed(vector color, vector alpha, const kernel& settings) noexcept -> vector {
            const doubles wide;
            const auto top = portable::Set(wide, settings.top);
            const auto weigh = [&](portable::VFromD<doubles> value,
                                   portable::VFromD<doubles> weight) -> portable::VFromD<doubles> {
                if (settings.premultiplies) {
                    const auto half = portable::Floor(portable::Mul(top, portable::Set(wide, 0.5)));
                    return portable::Floor(portable::Div(portable::MulAdd(value, weight, half), top));
                }

                const auto empty = portable::Eq(weight, portable::Zero(wide));
                const auto divisor = portable::IfThenElse(empty, portable::Set(wide, 1.0), weight);
                const auto half = portable::Floor(portable::Mul(weight, portable::Set(wide, 0.5)));
                const auto quotient =
                    portable::Floor(portable::Div(portable::MulAdd(value, top, half), divisor));
                return portable::IfThenZeroElse(empty, portable::Min(quotient, top));
            };

            const auto lower =
                weigh(portable::PromoteLowerTo(wide, color), portable::PromoteLowerTo(wide, alpha));
            const auto upper =
                weigh(portable::PromoteUpperTo(wide, color), portable::PromoteUpperTo(wide, alpha));
            const portable::Rebind<float, doubles> narrower;
            return portable::Combine(floats{}, portable::DemoteTo(narrower, upper),
                                     portable::DemoteTo(narrower, lower));
        }

        template <typename SampleType>
        HWY_INLINE HWY_ATTR auto load(std::span<const SampleType> plane, std::size_t column) noexcept
            -> vector {
            const auto loaded =
                portable::LoadU(portable::Rebind<SampleType, floats>{}, plane.subspan(column).data());
            return portable::ConvertTo(floats{}, portable::PromoteTo(integers{}, loaded));
        }

        HWY_INLINE HWY_ATTR auto rounded(vector value, const kernel& settings) noexcept -> whole_vector {
            const floats lanes;
            if (settings.reweighs) {
                value =
                    portable::Min(portable::Max(value, portable::Zero(lanes)), portable::Set(lanes, 1.0f));
            }

            return portable::ConvertInRangeTo(
                integers{},
                portable::MulAdd(value, portable::Set(lanes, settings.top), portable::Set(lanes, 0.5f)));
        }

        template <typename SampleType>
        HWY_INLINE HWY_ATTR auto quarter(const kernel& settings, const row_inputs<SampleType>& row,
                                         std::size_t column, whole_vector& red, whole_vector& green,
                                         whole_vector& blue, whole_vector& opacity) noexcept -> void {
            const floats lanes;
            const integers whole;
            const auto top = portable::Set(lanes, settings.top);
            const auto half = portable::Set(lanes, 0.5f);
            const auto chroma = [&](std::span<const SampleType> samples,
                                    std::span<const float> sums) -> vector {
                return sums.empty() ? load(samples, column)
                                    : portable::LoadU(lanes, sums.subspan(column).data());
            };

            const auto luma = load(row.luma, column);
            if (settings.color) {
                const auto blue_chroma = chroma(row.blue_samples, row.blue_sums);
                const auto red_chroma = chroma(row.red_samples, row.red_sums);
                const auto red_value = portable::MulAdd(
                    luma, portable::Set(lanes, settings.weights.red_luma),
                    portable::MulAdd(red_chroma, portable::Set(lanes, settings.weights.red_chroma),
                                     portable::Set(lanes, settings.weights.red_offset)));
                const auto green_value = portable::MulAdd(
                    luma, portable::Set(lanes, settings.weights.luma_scale),
                    portable::NegMulAdd(
                        red_chroma, portable::Set(lanes, settings.weights.green_red),
                        portable::NegMulAdd(blue_chroma, portable::Set(lanes, settings.weights.green_blue),
                                            portable::Set(lanes, settings.weights.green_offset))));
                const auto blue_value = portable::MulAdd(
                    luma, portable::Set(lanes, settings.weights.blue_luma),
                    portable::MulAdd(blue_chroma, portable::Set(lanes, settings.weights.blue_chroma),
                                     portable::Set(lanes, settings.weights.blue_offset)));
                red = rounded(red_value, settings);
                green = rounded(green_value, settings);
                blue = rounded(blue_value, settings);
            } else {
                red = rounded(portable::MulAdd(luma, portable::Set(lanes, settings.weights.luma_scale),
                                               portable::Set(lanes, settings.weights.luma_offset)),
                              settings);
                green = red;
                blue = red;
            }

            opacity = portable::ConvertInRangeTo(whole, top);
            if (!row.alpha.empty()) {
                const auto fraction =
                    portable::Div(load(row.alpha, column), portable::Set(lanes, settings.maximum));
                opacity = portable::ConvertInRangeTo(
                    whole, portable::Min(portable::MulAdd(fraction, top, half), top));
            }
            if (settings.reweighs) {
                const auto weight = portable::ConvertTo(lanes, opacity);
                red = portable::ConvertInRangeTo(
                    whole, reweighed(portable::ConvertTo(lanes, red), weight, settings));
                green = portable::ConvertInRangeTo(
                    whole, reweighed(portable::ConvertTo(lanes, green), weight, settings));
                blue = portable::ConvertInRangeTo(
                    whole, reweighed(portable::ConvertTo(lanes, blue), weight, settings));
            }
        }

        template <typename SampleType, typename OutputType>
        HWY_ATTR auto convert_span(const kernel& settings, const row_inputs<SampleType>& row,
                                   std::span<OutputType> output) noexcept -> void {
            const portable::Repartition<std::int16_t, floats> shorts;
            const stored_tag<OutputType> stored;
            const auto count = portable::Lanes(floats{});
            const auto group = portable::Lanes(stored);
            const auto channels = std::size_t{settings.output.channels};
            const auto store = [&](auto red, auto green, auto blue, auto opacity,
                                   std::size_t column) -> void {
                const auto target = output.subspan(column * channels).data();
                if (!settings.output.color && !settings.output.alpha) {
                    portable::StoreU(red, stored, target);
                } else if (!settings.output.color) {
                    portable::StoreInterleaved2(red, opacity, stored, target);
                } else if (!settings.output.alpha) {
                    portable::StoreInterleaved3(red, green, blue, stored, target);
                } else if (settings.output.bgr) {
                    portable::StoreInterleaved4(blue, green, red, opacity, stored, target);
                } else {
                    portable::StoreInterleaved4(red, green, blue, opacity, stored, target);
                }
            };

            auto red = portable::Zero(integers{});
            auto green = red;
            auto blue = red;
            auto opacity = red;
            auto next_red = red;
            auto next_green = red;
            auto next_blue = red;
            auto next_opacity = red;
            for (auto column = 0uz; column < row.luma.size(); column += group) {
                quarter(settings, row, column, red, green, blue, opacity);
                quarter(settings, row, column + count, next_red, next_green, next_blue, next_opacity);
                if constexpr (sizeof(OutputType) == 2) {
                    store(portable::OrderedDemote2To(stored, red, next_red),
                          portable::OrderedDemote2To(stored, green, next_green),
                          portable::OrderedDemote2To(stored, blue, next_blue),
                          portable::OrderedDemote2To(stored, opacity, next_opacity), column);
                } else {
                    const auto red_low = portable::OrderedDemote2To(shorts, red, next_red);
                    const auto green_low = portable::OrderedDemote2To(shorts, green, next_green);
                    const auto blue_low = portable::OrderedDemote2To(shorts, blue, next_blue);
                    const auto opacity_low = portable::OrderedDemote2To(shorts, opacity, next_opacity);
                    quarter(settings, row, column + (count * 2), red, green, blue, opacity);
                    quarter(settings, row, column + (count * 3), next_red, next_green, next_blue,
                            next_opacity);
                    store(portable::OrderedDemote2To(stored, red_low,
                                                     portable::OrderedDemote2To(shorts, red, next_red)),
                          portable::OrderedDemote2To(stored, green_low,
                                                     portable::OrderedDemote2To(shorts, green, next_green)),
                          portable::OrderedDemote2To(stored, blue_low,
                                                     portable::OrderedDemote2To(shorts, blue, next_blue)),
                          portable::OrderedDemote2To(
                              stored, opacity_low, portable::OrderedDemote2To(shorts, opacity, next_opacity)),
                          column);
                }
            }
        }

        struct lines {
            std::size_t near;
            std::size_t far;
            float near_weight;
            float far_weight;
        };

        auto lines_of(const yuv::planes& source, std::uint32_t row) noexcept -> lines {
            if (source.layout != yuv::layout::yuv420) {
                return {.near = row, .far = row, .near_weight = 4.0f, .far_weight = 0.0f};
            }

            const auto line = std::size_t{row / 2};
            const auto odd = row % 2 == 1;
            const auto far = static_cast<std::size_t>(std::clamp<std::int64_t>(
                static_cast<std::int64_t>(line) + (odd ? 1 : -1), 0, (std::int64_t{source.height} - 1) / 2));
            if (source.down == yuv::siting::between) {
                return {.near = line, .far = far, .near_weight = 3.0f, .far_weight = 1.0f};
            }
            if ((source.down == yuv::siting::on_first) == odd) {
                return {.near = line, .far = far, .near_weight = 2.0f, .far_weight = 2.0f};
            }

            return {.near = line, .far = line, .near_weight = 4.0f, .far_weight = 0.0f};
        }

        template <typename SampleType>
        auto deinterleave(const yuv::plane& plane, std::size_t line, std::span<SampleType> blue,
                          std::span<SampleType> red) noexcept -> void {
            const auto pairs = samples_of<SampleType>(plane, line, blue.size() * 2);
            for (auto i = 0uz; i < blue.size(); i++) {
                blue[i] = pairs[i * 2];
                red[i] = pairs[(i * 2) + 1];
            }
        }

        template <typename SampleType>
        HWY_ATTR auto upsample(const yuv::planes& source, const lines& rows, std::span<const SampleType> near,
                               std::span<const SampleType> far, std::span<float> sums,
                               std::span<float> chroma) noexcept -> void {
            const floats lanes;
            const portable::Rebind<SampleType, floats> narrow;
            const auto count = portable::Lanes(lanes);
            const auto width = near.size();

            const auto load_some = [&](std::span<const SampleType> samples, std::size_t column) -> vector {
                const auto loaded =
                    portable::LoadN(narrow, samples.subspan(column).data(), std::min(count, width - column));
                return portable::ConvertTo(lanes, portable::PromoteTo(integers{}, loaded));
            };
            const auto near_weight = portable::Set(lanes, rows.near_weight);
            const auto far_weight = portable::Set(lanes, rows.far_weight);
            for (auto column = 0uz; column < width; column += count) {
                const auto blended = portable::MulAdd(load_some(near, column), near_weight,
                                                      portable::Mul(load_some(far, column), far_weight));
                portable::StoreU(blended, lanes, sums.subspan(column + 1).data());
            }

            sums[0] = sums[1];
            sums[width + 1] = sums[width];

            const auto on_column = source.across == yuv::siting::on_first;
            const auto even_own = portable::Set(lanes, on_column ? 4.0f : 3.0f);
            const auto even_left = portable::Set(lanes, on_column ? 0.0f : 1.0f);
            const auto odd_own = portable::Set(lanes, on_column ? 2.0f : 3.0f);
            const auto odd_right = portable::Set(lanes, on_column ? 2.0f : 1.0f);
            for (auto column = 0uz; column < width; column += count) {
                const auto centre = portable::LoadU(lanes, sums.subspan(column + 1).data());
                const auto even = portable::MulAdd(
                    centre, even_own,
                    portable::Mul(portable::LoadU(lanes, sums.subspan(column).data()), even_left));
                const auto odd = portable::MulAdd(
                    centre, odd_own,
                    portable::Mul(portable::LoadU(lanes, sums.subspan(column + 2).data()), odd_right));
                portable::StoreInterleaved2(even, odd, lanes, chroma.subspan(column * 2).data());
            }
        }

        template <typename SampleType, typename OutputType>
        auto convert_rows(const yuv::planes& source, const media::pixels& destination) -> void {
            const auto settings = kernel_of(source, destination);
            const auto count = portable::Lanes(floats{});
            const auto group = portable::Lanes(stored_tag<OutputType>{});
            const auto width = std::size_t{source.width};
            const auto full = width - (width % group);
            const auto channels = std::size_t{settings.output.channels};
            const auto stride = destination.stride.value_or(destination.info.row_bytes());
            const auto subsampled = settings.color && source.layout != yuv::layout::yuv444;
            const auto planar = settings.color && !subsampled;

            auto sums = std::vector<float>(width + count + 2);
            auto blue_sums = std::vector<float>((width + group) * 2);
            auto red_sums = std::vector<float>(blue_sums.size());
            auto tails = std::vector<SampleType>(group * 4);
            auto output_tail = std::vector<OutputType>(group * channels);

            const auto chroma_width = (width + 1) / 2;
            auto split = std::vector<SampleType>(source.interleaved ? chroma_width * 4 : 0);
            const auto near_blue = std::span{split}.first(source.interleaved ? chroma_width : 0);
            const auto near_red = std::span{split}.subspan(near_blue.size(), near_blue.size());
            const auto far_blue = std::span{split}.subspan(near_blue.size() * 2, near_blue.size());
            const auto far_red = std::span{split}.subspan(near_blue.size() * 3, near_blue.size());

            for (auto row = std::uint32_t{}; row < source.height; row++) {
                if (subsampled && source.interleaved) {
                    const auto rows = lines_of(source, row);
                    deinterleave<SampleType>(source.u, rows.near, near_blue, near_red);
                    deinterleave<SampleType>(source.u, rows.far, far_blue, far_red);
                    upsample<SampleType>(source, rows, near_blue, far_blue, sums, blue_sums);
                    upsample<SampleType>(source, rows, near_red, far_red, sums, red_sums);
                } else if (subsampled) {
                    const auto rows = lines_of(source, row);
                    upsample<SampleType>(
                        source, rows, samples_of<SampleType>(source.u, rows.near, chroma_width),
                        samples_of<SampleType>(source.u, rows.far, chroma_width), sums, blue_sums);
                    upsample<SampleType>(
                        source, rows, samples_of<SampleType>(source.v, rows.near, chroma_width),
                        samples_of<SampleType>(source.v, rows.far, chroma_width), sums, red_sums);
                }

                const auto empty = std::span<const SampleType>{};
                const auto luma = samples_of<SampleType>(source.y, row, width);
                const auto alpha = source.alpha ? samples_of<SampleType>(*source.alpha, row, width) : empty;
                const auto blue = planar ? samples_of<SampleType>(source.u, row, width) : empty;
                const auto red = planar ? samples_of<SampleType>(source.v, row, width) : empty;
                const auto output = std::span{
                    reinterpret_cast<OutputType*>(destination.data.subspan(row * stride).data()),
                    width * channels,
                };

                const auto first = [&](std::span<const SampleType> samples) -> std::span<const SampleType> {
                    return samples.empty() ? samples : samples.first(full);
                };
                const auto inputs = row_inputs<SampleType>{
                    .luma = luma.first(full),
                    .alpha = first(alpha),
                    .blue_samples = first(blue),
                    .red_samples = first(red),
                    .blue_sums = subsampled ? std::span<const float>{blue_sums} : std::span<const float>{},
                    .red_sums = subsampled ? std::span<const float>{red_sums} : std::span<const float>{},
                };
                convert_span<SampleType, OutputType>(settings, inputs, output);
                if (full == width) {
                    continue;
                }

                const auto padded = [&](std::span<const SampleType> samples,
                                        std::size_t index) -> std::span<const SampleType> {
                    if (samples.empty()) {
                        return samples;
                    }

                    const auto tail = std::span{tails}.subspan(index * group, group);
                    std::ranges::copy(samples.subspan(full), tail.begin());
                    return tail;
                };
                const auto rest = row_inputs<SampleType>{
                    .luma = padded(luma, 0),
                    .alpha = padded(alpha, 1),
                    .blue_samples = padded(blue, 2),
                    .red_samples = padded(red, 3),
                    .blue_sums = inputs.blue_sums.empty() ? inputs.blue_sums : inputs.blue_sums.subspan(full),
                    .red_sums = inputs.red_sums.empty() ? inputs.red_sums : inputs.red_sums.subspan(full),
                };
                convert_span<SampleType, OutputType>(settings, rest, std::span{output_tail});
                const auto remainder = std::as_bytes(std::span{output_tail}.first((width - full) * channels));
                const auto start = (row * stride) + (full * channels * sizeof(OutputType));
                std::ranges::copy(remainder, destination.data.subspan(start).begin());
            }
        }

        auto convert(const yuv::planes& source, const media::pixels& destination) -> void {
            const auto wide = detail::layout_of(destination.info.format).sample_bytes == 2;
            if (source.depth > 8 && wide) {
                convert_rows<std::uint16_t, std::uint16_t>(source, destination);
            } else if (source.depth > 8) {
                convert_rows<std::uint16_t, std::uint8_t>(source, destination);
            } else if (wide) {
                convert_rows<std::uint8_t, std::uint16_t>(source, destination);
            } else {
                convert_rows<std::uint8_t, std::uint8_t>(source, destination);
            }
        }
    } // namespace
} // namespace rei::media::yuv::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rei::media::yuv {
    namespace {
        HWY_EXPORT(convert);
    } // namespace

    auto coefficients_of(const yuv::planes& source) noexcept -> yuv::coefficients {
        const auto identity = source.matrix == yuv::matrix::identity;
        const auto shift = source.depth - 8;
        const auto stored = source.high_bits ? static_cast<float>(1U << (16 - source.depth)) : 1.0f;
        const auto maximum = static_cast<float>((1U << source.depth) - 1) * stored;
        const auto luma_bias = source.full_range ? 0.0f : static_cast<float>(16 << shift) * stored;
        const auto luma_range = source.full_range ? maximum : static_cast<float>(219 << shift) * stored;
        const auto chroma_bias = identity ? luma_bias : static_cast<float>(1 << (source.depth - 1)) * stored;
        const auto chroma_range =
            identity || source.full_range ? luma_range : static_cast<float>(224 << shift) * stored;
        const auto weight = source.layout == yuv::layout::yuv444 ? 1.0f : 16.0f;
        const auto luma_scale = 1.0f / luma_range;
        const auto luma_offset = -luma_bias / luma_range;
        const auto chroma_scale = 1.0f / (weight * chroma_range);
        const auto chroma_offset = -chroma_bias / chroma_range;

        auto coefficients = std::pair{0.299f, 0.114f};
        if (source.matrix == yuv::matrix::bt709) {
            coefficients = {0.2126f, 0.0722f};
        } else if (source.matrix == yuv::matrix::bt2020) {
            coefficients = {0.2627f, 0.0593f};
        }

        const auto [red, blue] = coefficients;
        const auto green = 1.0f - red - blue;
        const auto red_cr = identity ? 1.0f : 2.0f * (1.0f - red);
        const auto blue_cb = identity ? 1.0f : 2.0f * (1.0f - blue);
        const auto green_cb = identity ? 0.0f : 2.0f * blue * (1.0f - blue) / green;
        const auto green_cr = identity ? 0.0f : 2.0f * red * (1.0f - red) / green;
        const auto chroma_luma = identity ? 0.0f : luma_scale;
        const auto chroma_base = identity ? 0.0f : luma_offset;

        return {
            .luma_scale = luma_scale,
            .luma_offset = luma_offset,
            .red_luma = chroma_luma,
            .red_chroma = red_cr * chroma_scale,
            .red_offset = chroma_base + (red_cr * chroma_offset),
            .green_blue = green_cb * chroma_scale,
            .green_red = green_cr * chroma_scale,
            .green_offset = luma_offset - ((green_cb + green_cr) * chroma_offset),
            .blue_luma = chroma_luma,
            .blue_chroma = blue_cb * chroma_scale,
            .blue_offset = chroma_base + (blue_cb * chroma_offset),
        };
    }

    auto convert(const yuv::planes& source, const media::pixels& destination) -> void {
        HWY_DYNAMIC_DISPATCH(convert)(source, destination);
    }
} // namespace rei::media::yuv
#endif
