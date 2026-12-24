#include <cstdint>
#include <format>
#include <source_location>
#include <string_view>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/composition.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/threefry.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/random.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        auto drawn(std::string_view name, detail::nodes::distribution distribution, const ml::random_key& key,
                   const ml::shape& shape, ml::dtype dtype, std::source_location location) -> ml::array {
            auto made = detail::operation::make(
                detail::nodes::random{.distribution = distribution, .key = key}, {}, dtype, shape, location);

            if (!made.error() && detail::refused_unless_floating(name, {made}, location)) {
                return detail::refused(name, {made}, ml::error_code::no_kernel,
                                       "its numbers are float16, bfloat16, float32 or float64", location);
            }

            return made;
        }
    } // namespace

    auto child_key(const ml::random_key& key, std::uint32_t index) noexcept -> ml::random_key {
        return detail::threefry({index, 1}, key);
    }

    auto uniform(const ml::random_key& key, const ml::shape& shape, ml::dtype dtype,
                 std::source_location location) -> ml::array {
        return drawn("uniform", detail::nodes::distribution::uniform, key, shape, dtype, location);
    }

    auto normal(const ml::random_key& key, const ml::shape& shape, ml::dtype dtype,
                std::source_location location) -> ml::array {
        return drawn("normal", detail::nodes::distribution::normal, key, shape, dtype, location);
    }

    auto dropout(const ml::array& value, const ml::random_key& key, double rate,
                 std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("dropout", {value}, location)) {
            return *refused;
        }
        const auto is_share = rate >= 0 && rate < 1;
        if (!is_share) {
            return detail::refused("dropout", {value}, ml::error_code::invalid_argument,
                                   std::format("a rate of {} is not at least 0 and below 1", rate), location);
        }

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto numbers = ml::uniform(key, value.shape(), ml::dtype::float32, location);
        return ml::select(here(numbers) < rate, {0, location}, here(here(value) * (1 / (1 - rate))));
    }
} // namespace rei::ml
