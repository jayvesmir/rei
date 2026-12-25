#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/gpu/scatter.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        constexpr auto bits_of_a_total = 62U;
        constexpr auto exponent_below_one = 126U;
    } // namespace

    auto choose_summing(const backend::facts& facts, std::string_view what, ml::dtype dtype,
                        std::uint64_t elements, std::uint64_t shares)
        -> std::expected<backend::summing, rei::error> {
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

        return backend::check_words(facts, dtype).transform([&] -> backend::summing {
            return adds_whole ? backend::summing::whole : backend::summing::floating;
        });
    }

    auto path_of(backend::summing summing, ml::dtype dtype) noexcept -> ml::path {
        if (dtype == ml::dtype::float64) {
            return ml::path::converted;
        }

        return summing == backend::summing::whole ? ml::path::hardware : ml::path::generic;
    }

    auto begin_sums(backend::recorder& recorder, backend::summing summing, const backend::tensor& shares,
                    std::uint64_t most_shares, const backend::tensor& result)
        -> std::expected<backend::sums, rei::error> {
        const auto is_whole = summing == backend::summing::whole;
        const auto total = is_whole ? ml::dtype::int64 : ml::dtype::float32;
        auto totals = result.dtype == total ? std::expected<backend::tensor, rei::error>{result}
                                            : recorder.scratch(total, result.extents);
        if (!totals) {
            return std::unexpected(std::move(totals).error());
        }

        if (auto cleared = backend::clear(recorder, *totals); !cleared) {
            return std::unexpected(std::move(cleared).error());
        }

        auto held = backend::converted(recorder, shares, ml::dtype::float32);
        if (!held) {
            return std::unexpected(std::move(held).error());
        }
        if (!is_whole) {
            return backend::sums{.shares = std::move(*held), .totals = std::move(*totals)};
        }

        auto exponents = backend::largest_exponents(recorder, {&*held, 1});
        if (!exponents) {
            return std::unexpected(std::move(exponents).error());
        }
        auto scaled = backend::converted(recorder, shares, ml::dtype::float32,
                                         {
                                             .exponents = *exponents,
                                             .top = exponent_below_one,
                                             .way = backend::way::up,
                                         });
        if (!scaled) {
            return std::unexpected(std::move(scaled).error());
        }

        const auto bits_of_a_share =
            bits_of_a_total - static_cast<std::uint32_t>(std::bit_width(most_shares));
        return backend::sums{
            .shares = std::move(*scaled),
            .totals = std::move(*totals),
            .unit = static_cast<float>(std::uint64_t{1} << bits_of_a_share),
            .back =
                {
                    .exponents = std::move(*exponents),
                    .top = exponent_below_one + bits_of_a_share,
                    .way = backend::way::back,
                    .hides_nan = true,
                },
        };
    }

    auto end_sums(backend::recorder& recorder, backend::summing summing, const backend::sums& sums,
                  const backend::tensor& result) -> backend::recorded {
        if (summing == backend::summing::floating && result.dtype == ml::dtype::float32) {
            return {};
        }

        return backend::convert(recorder, sums.totals, result, sums.back);
    }
} // namespace rei::ml::backend
