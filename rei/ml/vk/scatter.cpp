#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/detail/scatter.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto bits_of_a_total = 62U;
        constexpr auto exponent_below_one = 126U;
    } // namespace

    auto choose_summing(const detail::facts& facts, std::string_view what, ml::dtype dtype,
                        std::uint64_t elements, std::uint64_t shares)
        -> std::expected<detail::summing, rei::error> {
        const auto adds_whole = facts.adds_int64 && elements <= facts.largest_buffer / sizeof(std::int64_t);
        if (!adds_whole && !facts.adds_float32) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("{} is a sum of atomic additions in the scope of the device, which has them "
                            "neither for {} int64 in one buffer nor for float32",
                            what, elements),
            });
        }
        const auto most_shares = facts.largest_buffer / sizeof(float);
        if (shares > most_shares) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} adds {} shares, and the device binds {} at most", what, shares, most_shares),
            });
        }
        if (dtype == ml::dtype::float64 && !facts.narrow_float64) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("{} is computed in float32, and engine_options::narrow_float64 is off", what),
            });
        }

        return detail::check_words(facts, dtype).transform([&] -> detail::summing {
            return adds_whole ? detail::summing::whole : detail::summing::floating;
        });
    }

    auto path_of(detail::summing summing, ml::dtype dtype) noexcept -> ml::path {
        if (dtype == ml::dtype::float64) {
            return ml::path::converted;
        }

        return summing == detail::summing::whole ? ml::path::hardware : ml::path::generic;
    }

    auto begin_sums(detail::recorder& recorder, detail::summing summing, const detail::tensor& shares,
                    std::uint64_t most_shares, const detail::tensor& result)
        -> std::expected<detail::sums, rei::error> {
        const auto is_whole = summing == detail::summing::whole;
        const auto total = is_whole ? ml::dtype::int64 : ml::dtype::float32;
        auto totals = result.dtype == total ? std::expected<detail::tensor, rei::error>{result}
                                            : recorder.scratch(total, result.extents);
        if (!totals) {
            return std::unexpected(std::move(totals).error());
        }

        if (auto cleared = detail::clear(recorder, *totals); !cleared) {
            return std::unexpected(std::move(cleared).error());
        }

        auto held = detail::converted(recorder, shares, ml::dtype::float32);
        if (!held) {
            return std::unexpected(std::move(held).error());
        }
        if (!is_whole) {
            return detail::sums{.shares = std::move(*held), .totals = std::move(*totals)};
        }

        auto exponents = detail::largest_exponents(recorder, {&*held, 1});
        if (!exponents) {
            return std::unexpected(std::move(exponents).error());
        }
        auto scaled = detail::converted(recorder, shares, ml::dtype::float32,
                                        {
                                            .exponents = *exponents,
                                            .top = exponent_below_one,
                                            .way = detail::way::up,
                                        });
        if (!scaled) {
            return std::unexpected(std::move(scaled).error());
        }

        const auto bits_of_a_share =
            bits_of_a_total - static_cast<std::uint32_t>(std::bit_width(most_shares));
        return detail::sums{
            .shares = std::move(*scaled),
            .totals = std::move(*totals),
            .unit = static_cast<float>(std::uint64_t{1} << bits_of_a_share),
            .back =
                {
                    .exponents = std::move(*exponents),
                    .top = exponent_below_one + bits_of_a_share,
                    .way = detail::way::back,
                    .hides_nan = true,
                },
        };
    }

    auto end_sums(detail::recorder& recorder, detail::summing summing, const detail::sums& sums,
                  const detail::tensor& result) -> detail::recorded {
        if (summing == detail::summing::floating && result.dtype == ml::dtype::float32) {
            return {};
        }

        return detail::convert(recorder, sums.totals, result, sums.back);
    }
} // namespace rei::ml::vk::detail
