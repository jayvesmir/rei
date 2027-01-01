#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/model.hpp"

namespace rei::ml {
    class parameters;

    template <typename PartType>
    concept part = requires(PartType& value) {
        { value.parameters() } -> std::same_as<ml::parameters>;
    };

    class parameters {
      public:
        enum class kind : std::uint8_t { trained, kept };

        struct entry {
            std::string name;
            std::reference_wrapper<ml::array> array;
            parameters::kind kind{parameters::kind::trained};
        };

      private:
        std::vector<parameters::entry> m_entries{};

      public:
        class item {
          private:
            friend class parameters;

            std::vector<parameters::entry> m_entries{};

            auto _append(std::string_view name, const ml::parameters& inner) -> void;

          public:
            item(std::string name, ml::array& array, parameters::kind kind = parameters::kind::trained);
            item(std::string name, std::optional<ml::array>& array);

            template <ml::part PartType> item(std::string_view name, PartType& inner) {
                _append(name, inner.parameters());
            }

            template <ml::part PartType> item(std::string_view name, std::optional<PartType>& inner) {
                if (inner) {
                    _append(name, inner->parameters());
                }
            }

            template <std::ranges::input_range RangeType>
                requires ml::part<std::ranges::range_value_t<RangeType>>
            item(std::string_view name, RangeType& parts) {
                auto index = 0uz;
                for (auto& inner : parts) {
                    _append(std::format("{}.{}", name, index), inner.parameters());
                    index++;
                }
            }
        };

        parameters() = default;
        parameters(std::initializer_list<parameters::item> items);
        explicit parameters(std::vector<parameters::entry> entries) noexcept;

        [[nodiscard]] auto entries() const noexcept -> std::span<const parameters::entry>;
        [[nodiscard]] auto trained() const -> std::vector<parameters::entry>;
    };

    namespace detail {
        [[nodiscard]] auto arrays_of(const ml::parameters& parameters) -> std::vector<ml::array>;
    } // namespace detail

    [[nodiscard]] auto assign(const ml::parameters& parameters, const ml::model& model)
        -> std::expected<std::vector<std::string>, rei::error>;
} // namespace rei::ml
