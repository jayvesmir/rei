#include <algorithm>
#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"
#include "rei/ml/vk/detail/scatter.hpp"
#include "rei/ml/vk/kernels/convert.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto bits_of_a_total = 62U;
        constexpr auto exponent_below_one = 126U;

        auto in_float32(detail::recorder& recorder, const detail::tensor& source,
                        const detail::scaling& scaling = {}) -> std::expected<detail::tensor, rei::error> {
            auto result = recorder.scratch(ml::dtype::float32, source.extents);
            if (result) {
                if (auto converted = detail::convert(recorder, source, *result, scaling); !converted) {
                    return std::unexpected(std::move(converted).error());
                }
            }

            return result;
        }
    } // namespace

    auto choose_summing(const detail::facts& facts, std::string_view what, ml::dtype dtype,
                        std::uint64_t elements) -> std::expected<detail::summing, rei::error> {
        const auto has = [&](gpu::vk::feature feature) -> bool {
            return std::ranges::contains(facts.features, feature);
        };
        const auto in_scope = !has(gpu::vk::feature::vulkan_memory_model) ||
                              has(gpu::vk::feature::vulkan_memory_model_device_scope);
        const auto adds_whole = has(gpu::vk::feature::shader_int64) &&
                                has(gpu::vk::feature::shader_buffer_int64_atomics) &&
                                elements <= facts.largest_buffer / sizeof(std::int64_t);
        const auto adds_floating = has(gpu::vk::feature::shader_buffer_float32_atomic_add_ext);

        if (!in_scope || (!adds_whole && !adds_floating)) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("{} is a sum of atomic additions in the scope of the device, which has them "
                            "neither for {} int64 in one buffer nor for float32",
                            what, elements),
            });
        }
        if (dtype == ml::dtype::float64 && !facts.narrow_float64) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("{} is computed in float32, and engine_options::narrow_float64 is off", what),
            });
        }

        return detail::word_variant_of<kernels::convert::variant>(facts, dtype)
            .transform([&](auto) -> detail::summing {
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

        auto cleared = *totals;
        cleared.extents = {detail::elements(result.extents)};
        cleared.storage.strides = {1};
        auto nothing = cleared;
        nothing.extents = {0};
        nothing.storage.strides = {0};
        if (auto copied = detail::copy(recorder, nothing, cleared); !copied) {
            return std::unexpected(std::move(copied).error());
        }

        auto held = shares.dtype == ml::dtype::float32 ? std::expected<detail::tensor, rei::error>{shares}
                                                       : in_float32(recorder, shares);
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
        auto scaled = in_float32(recorder, shares,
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
