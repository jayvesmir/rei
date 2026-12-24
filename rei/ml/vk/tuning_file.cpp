#include <expected>
#include <filesystem>

#include "rei/core/error.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/tuning.hpp"
#include "rei/ml/vk/tuning_file.hpp"

namespace rei::ml::vk {
    auto open_tuning([[maybe_unused]] const std::filesystem::path& file)
        -> std::expected<vk::tuning, rei::error> {
        return std::unexpected(rei::error{ml::error_code::no_kernel, "tables are not read yet"});
    }

    auto save_tuning([[maybe_unused]] const std::filesystem::path& file,
                     [[maybe_unused]] const vk::tuning& tuning) -> std::expected<void, rei::error> {
        return std::unexpected(rei::error{ml::error_code::no_kernel, "tables are not written yet"});
    }
} // namespace rei::ml::vk
