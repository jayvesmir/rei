#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/mapped_file.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    struct totals {
        std::uint64_t tensors{};
        std::uint64_t parameters{};
        std::uint64_t bytes{};
    };

    class model {
      public:
        struct entry {
            std::string name;
            ml::tensor_view tensor;
        };

      private:
        std::vector<model::entry> m_entries{};
        std::map<std::string, std::string, std::less<>> m_metadata{};
        std::vector<ml::tensor> m_owned{};
        std::vector<core::mapped_file> m_mappings{};

      public:
        model() = default;
        model(const model&) = delete;
        model(model&&) noexcept = default;
        auto operator=(const model&) -> model& = delete;
        auto operator=(model&&) noexcept -> model& = default;

        [[nodiscard]] static auto make(std::vector<model::entry> entries)
            -> std::expected<ml::model, rei::error>;

        [[nodiscard]] auto add(std::string name, ml::tensor_view tensor) -> std::expected<void, rei::error>;
        [[nodiscard]] auto add(std::string name, ml::tensor tensor) -> std::expected<void, rei::error>;
        auto keep(core::mapped_file mapping) -> void;

        [[nodiscard]] auto entries() const noexcept -> std::span<const model::entry>;
        [[nodiscard]] auto find(std::string_view name) const noexcept
            -> std::optional<std::reference_wrapper<const ml::tensor_view>>;
        [[nodiscard]] auto group(std::string_view prefix) const noexcept -> std::span<const model::entry>;

        [[nodiscard]] auto metadata() const noexcept
            -> const std::map<std::string, std::string, std::less<>>&;
        [[nodiscard]] auto metadata() noexcept -> std::map<std::string, std::string, std::less<>>&;
    };

    [[nodiscard]] auto total(std::span<const model::entry> entries) noexcept -> ml::totals;
} // namespace rei::ml
