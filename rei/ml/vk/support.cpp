#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk {
    namespace {
        using gpu::vk::component_type;
        using gpu::vk::feature;

        struct dtype_support {
            ml::dtype dtype;
            std::optional<std::span<const feature>> bits{};
            std::optional<std::span<const feature>> storage{};
            std::optional<std::span<const feature>> arithmetic{};
            std::optional<component_type> component{};
            std::optional<std::span<const feature>> matrix{};
        };

        constexpr auto no_features = std::array<feature, 0>{};
        constexpr auto int8_storage = std::array{
            feature::storage_buffer8_bit_access,
            feature::uniform_and_storage_buffer8_bit_access,
            feature::shader_int8,
        };
        constexpr auto int16_storage = std::array{
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_int16,
        };
        constexpr auto float16_storage = std::array{
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_float16,
        };
        constexpr auto bfloat16_storage =
            std::array{feature::storage_buffer16_bit_access, feature::shader_b_float16_type_khr};
        constexpr auto float8_storage =
            std::array{feature::storage_buffer8_bit_access, feature::shader_float8_ext};
        constexpr auto int8_arithmetic = std::array{feature::shader_int8};
        constexpr auto int16_arithmetic = std::array{feature::shader_int16};
        constexpr auto float16_arithmetic = std::array{feature::shader_float16};
        constexpr auto int64_features = std::array{feature::shader_int64};
        constexpr auto float64_features = std::array{feature::shader_float64};

        constexpr auto word_matrix =
            std::array{feature::cooperative_matrix_khr, feature::vulkan_memory_model};
        constexpr auto int8_matrix = std::array{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer8_bit_access,
            feature::uniform_and_storage_buffer8_bit_access,
            feature::shader_int8,
        };
        constexpr auto int16_matrix = std::array{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_int16,
        };
        constexpr auto float16_matrix = std::array{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer16_bit_access,
            feature::uniform_and_storage_buffer16_bit_access,
            feature::shader_float16,
        };
        constexpr auto bfloat16_matrix = std::array{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer16_bit_access,
            feature::shader_b_float16_type_khr,
            feature::shader_b_float16_cooperative_matrix_khr,
        };
        constexpr auto float8_matrix = std::array{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::storage_buffer8_bit_access,
            feature::shader_float8_ext,
            feature::shader_float8_cooperative_matrix_ext,
        };
        constexpr auto int64_matrix =
            std::array{feature::cooperative_matrix_khr, feature::vulkan_memory_model, feature::shader_int64};
        constexpr auto float64_matrix = std::array{
            feature::cooperative_matrix_khr,
            feature::vulkan_memory_model,
            feature::shader_float64,
        };

        constexpr auto table = std::array{
            dtype_support{
                .dtype = ml::dtype::boolean,
                .bits = no_features,
                .storage = int8_storage,
                .arithmetic = no_features,
            },
            dtype_support{.dtype = ml::dtype::float4},
            dtype_support{.dtype = ml::dtype::float6_e2m3},
            dtype_support{.dtype = ml::dtype::float6_e3m2},
            dtype_support{
                .dtype = ml::dtype::uint8,
                .bits = no_features,
                .storage = int8_storage,
                .arithmetic = int8_arithmetic,
                .component = component_type::uint8,
                .matrix = int8_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::int8,
                .bits = no_features,
                .storage = int8_storage,
                .arithmetic = int8_arithmetic,
                .component = component_type::sint8,
                .matrix = int8_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::float8_e5m2,
                .bits = no_features,
                .storage = float8_storage,
                .component = component_type::float8_e5m2,
                .matrix = float8_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::float8_e4m3,
                .bits = no_features,
                .storage = float8_storage,
                .component = component_type::float8_e4m3,
                .matrix = float8_matrix,
            },
            dtype_support{.dtype = ml::dtype::float8_e8m0},
            dtype_support{.dtype = ml::dtype::float8_e4m3fnuz, .bits = no_features},
            dtype_support{.dtype = ml::dtype::float8_e5m2fnuz, .bits = no_features},
            dtype_support{
                .dtype = ml::dtype::int16,
                .bits = no_features,
                .storage = int16_storage,
                .arithmetic = int16_arithmetic,
                .component = component_type::sint16,
                .matrix = int16_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::uint16,
                .bits = no_features,
                .storage = int16_storage,
                .arithmetic = int16_arithmetic,
                .component = component_type::uint16,
                .matrix = int16_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::float16,
                .bits = no_features,
                .storage = float16_storage,
                .arithmetic = float16_arithmetic,
                .component = component_type::float16,
                .matrix = float16_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::bfloat16,
                .bits = no_features,
                .storage = bfloat16_storage,
                .component = component_type::bfloat16,
                .matrix = bfloat16_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::int32,
                .bits = no_features,
                .storage = no_features,
                .arithmetic = no_features,
                .component = component_type::sint32,
                .matrix = word_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::uint32,
                .bits = no_features,
                .storage = no_features,
                .arithmetic = no_features,
                .component = component_type::uint32,
                .matrix = word_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::float32,
                .bits = no_features,
                .storage = no_features,
                .arithmetic = no_features,
                .component = component_type::float32,
                .matrix = word_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::complex64,
                .bits = no_features,
                .storage = no_features,
                .arithmetic = no_features,
            },
            dtype_support{
                .dtype = ml::dtype::float64,
                .bits = no_features,
                .storage = float64_features,
                .arithmetic = float64_features,
                .component = component_type::float64,
                .matrix = float64_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::int64,
                .bits = no_features,
                .storage = int64_features,
                .arithmetic = int64_features,
                .component = component_type::sint64,
                .matrix = int64_matrix,
            },
            dtype_support{
                .dtype = ml::dtype::uint64,
                .bits = no_features,
                .storage = int64_features,
                .arithmetic = int64_features,
                .component = component_type::uint64,
                .matrix = int64_matrix,
            },
        };

        static_assert(std::ranges::all_of(std::views::iota(0uz, table.size()), [](std::size_t index) -> bool {
            return std::to_underlying(table[index].dtype) == index;
        }));
        static_assert(table.size() == std::to_underlying(ml::dtype::uint64) + 1uz);
    } // namespace

    auto support(const gpu::vk::device& device, ml::dtype dtype) noexcept -> vk::levels {
        const auto enabled = [&](vk::level level) -> bool {
            const auto needed = vk::features(dtype, level);
            return needed &&
                   std::ranges::all_of(*needed, [&](feature wanted) -> bool { return device.has(wanted); });
        };

        return {
            .bits = enabled(vk::level::bits),
            .storage = enabled(vk::level::storage),
            .arithmetic = enabled(vk::level::arithmetic),
        };
    }

    auto features(ml::dtype dtype, vk::level level) noexcept
        -> std::optional<std::span<const gpu::vk::feature>> {
        const auto& row = table[std::to_underlying(dtype)];

        switch (level) {
        case vk::level::bits:
            return row.bits;
        case vk::level::storage:
            return row.storage;
        case vk::level::arithmetic:
            return row.arithmetic;
        }

        std::unreachable();
    }

    auto features(const ml::model& model, vk::level level) -> std::vector<gpu::vk::feature> {
        auto result = std::vector<gpu::vk::feature>{};
        for (const auto& entry : model.entries()) {
            for (const auto wanted :
                 vk::features(entry.tensor.dtype(), level).value_or(std::span<const feature>{})) {
                if (!std::ranges::contains(result, wanted)) {
                    result.push_back(wanted);
                }
            }
        }

        return result;
    }

    auto component(ml::dtype dtype) noexcept -> std::optional<gpu::vk::component_type> {
        return table[std::to_underlying(dtype)].component;
    }

    auto matrix_features(ml::dtype dtype) noexcept -> std::optional<std::span<const gpu::vk::feature>> {
        return table[std::to_underlying(dtype)].matrix;
    }
} // namespace rei::ml::vk
