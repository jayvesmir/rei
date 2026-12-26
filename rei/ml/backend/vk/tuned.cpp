#include "rei/ml/backend/vk/tuned.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/winograd.hpp"
#include "rei/ml/backend/vk/shaders.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::backend::vk {
    namespace {
        constexpr auto names_of_preferences = std::to_array<std::string_view>({
            "speed",
            "accuracy",
            "matrices",
            "plain compute",
        });
        constexpr auto kernels_of_winograd = std::to_array<std::string_view>({
            "winograd_apart",
            "winograd_together",
            "matmul",
        });

        static_assert(names_of_preferences.size() == std::to_underlying(ml::preference::plain) + 1uz);

        auto hash_of_shaders(std::string_view kernel, std::uint32_t variant)
            -> std::expected<std::uint64_t, rei::error> {
            if (kernel != "winograd") {
                return vk::module_of(kernel, variant)
                    .transform([](std::span<const std::uint32_t> words) -> std::uint64_t {
                        return vk::hash_of(words);
                    });
            }
            if (!std::ranges::contains(backend::sides_of_winograd, variant)) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    std::format("there are no tiles of {} by Winograd", variant),
                });
            }

            auto hash = vk::hash_of_nothing;
            for (const auto each : kernels_of_winograd) {
                hash = vk::hash_of(vk::modules_of(each).front(), hash);
            }

            return hash;
        }

        auto runs(const backend::facts& facts, const ml::vk::tuned_operation& entry) -> bool {
            static constexpr auto on_matrices =
                std::to_array<std::string_view>({"matrices", "convolve_tiles", "correlate_tiles"});
            if (!std::ranges::contains(on_matrices, entry.kernel)) {
                return !entry.lanes;
            }

            return !facts.multiplied.empty() && entry.lanes && std::has_single_bit(*entry.lanes) &&
                   *entry.lanes >= facts.lanes.min && *entry.lanes <= facts.lanes.max;
        }
    } // namespace

    // FNV-1a in 64 bits, by G. Fowler, L. C. Noll and K.-P. Vo ("The FNV Non-Cryptographic Hash
    // Algorithm", 2026, RFC 9923, https://www.rfc-editor.org/rfc/rfc9923).
    auto hash_of(std::span<const std::uint32_t> words, std::uint64_t before) noexcept -> std::uint64_t {
        auto hash = before;
        for (const auto byte : std::as_bytes(words)) {
            hash = (hash ^ std::to_integer<std::uint64_t>(byte)) * 0x100000001B3;
        }

        return hash;
    }

    auto entry_of(const ml::array& array, const backend::candidate& candidate)
        -> std::expected<ml::vk::tuned_operation, rei::error> {
        return hash_of_shaders(*candidate.choice.kernel, candidate.choice.variant)
            .transform([&](std::uint64_t hash) -> ml::vk::tuned_operation {
                return {
                    .operation = backend::operation_of(array),
                    .kernel = std::string{*candidate.choice.kernel},
                    .variant = candidate.choice.variant,
                    .lanes = candidate.choice.lanes,
                    .shader = hash,
                };
            });
    }

    auto table_of(const backend::facts& facts, const ml::vk::tuning& tuning, std::string_view device)
        -> vk::table {
        auto table = vk::table{};
        const auto count = tuning.operations.size();
        if (count > 0 && tuning.device != device) {
            table.unused.push_back(std::format("all {} operations: they were measured on {}, this is {}",
                                               count, tuning.device, device));
            return table;
        }
        if (count > 0 && facts.prefer != ml::preference::speed) {
            table.unused.push_back(std::format("all {} operations: the engine prefers {}, whatever is faster",
                                               count,
                                               names_of_preferences[std::to_underlying(facts.prefer)]));
            return table;
        }

        for (const auto& entry : tuning.operations) {
            const auto hash = hash_of_shaders(entry.kernel, entry.variant);
            if (!hash) {
                table.unused.push_back(std::format("{}: {}", entry.operation, hash.error().detail()));
            } else if (*hash != entry.shader) {
                table.unused.push_back(std::format("{}: the shader of {} has changed since it was measured",
                                                   entry.operation, entry.kernel));
            } else if (!runs(facts, entry)) {
                table.unused.push_back(std::format("{}: this device does not run {} in {}", entry.operation,
                                                   entry.kernel,
                                                   entry.lanes ? std::format("{} lanes", *entry.lanes)
                                                               : "a number of lanes that is not given"));
            } else if (!table.choices
                            .emplace(entry.operation,
                                     backend::tuned_kernel{
                                         .kernel = entry.kernel,
                                         .variant = entry.variant,
                                         .lanes = entry.lanes,
                                     })
                            .second) {
                table.unused.push_back(std::format("{}: the table has it twice", entry.operation));
            }
        }

        return table;
    }
} // namespace rei::ml::backend::vk
