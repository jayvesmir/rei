#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/optimizer.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        using detail::operation;
        namespace nodes = detail::nodes;

        struct step {
            std::span<const ml::array> inputs;
            std::size_t input;
            ml::array result;
            ml::array slope;
            std::source_location location;

            [[nodiscard]] auto here(ml::array array) const -> ml::operand {
                return {std::move(array), location};
            }
            [[nodiscard]] auto here(std::int32_t number) const -> ml::operand { return {number, location}; }
        };

        auto slope_dtype(ml::dtype dtype) noexcept -> std::optional<ml::dtype> {
            switch (dtype) {
            case ml::dtype::float16:
            case ml::dtype::bfloat16:
            case ml::dtype::float32:
            case ml::dtype::float64:
                return dtype;
            case ml::dtype::float8_e4m3:
            case ml::dtype::float8_e5m2:
            case ml::dtype::float8_e4m3fnuz:
            case ml::dtype::float8_e5m2fnuz:
                return ml::dtype::float32;
            default:
                return std::nullopt;
            }
        }

        auto pull([[maybe_unused]] const nodes::leaf& node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        auto pull([[maybe_unused]] const nodes::full& node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        auto pull([[maybe_unused]] const nodes::random& node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        auto pull(const nodes::unary& node, const step& step) -> std::optional<ml::array> {
            const auto input = step.here(step.inputs[0]);
            const auto result = step.here(step.result);
            const auto slope = step.here(step.slope);
            const auto one = step.here(1);

            switch (node.function) {
            case nodes::function::exp:
                return slope * result;
            case nodes::function::log:
                return slope / input;
            case nodes::function::sqrt:
                return slope / (result + result);
            case nodes::function::reciprocal:
                return slope * (result * -result);
            case nodes::function::tanh:
                return slope * (one - (result * result));
            case nodes::function::sigmoid:
                return slope * (result * (one - result));
            case nodes::function::relu:
                return ml::select(result > 0, slope, 0);
            case nodes::function::leaky_relu:
                return ml::select((node.parameter < 0 ? input : result) > 0, slope,
                                  slope * ml::operand{node.parameter, step.location});
            case nodes::function::absolute:
                return ml::select(input > 0, slope, step.here(ml::select(input < 0, -slope, 0)));
            }

            std::unreachable();
        }

        auto pull(nodes::binary node, const step& step) -> std::optional<ml::array> {
            const auto left = step.here(step.inputs[0]);
            const auto right = step.here(step.inputs[1]);
            const auto slope = step.here(step.slope);
            const auto zero = step.here(0);
            const auto is_left = step.input == 0;

            switch (node) {
            case nodes::binary::add:
                return step.slope;
            case nodes::binary::subtract:
                return is_left ? step.slope : -slope;
            case nodes::binary::multiply:
                return slope * (is_left ? right : left);
            case nodes::binary::divide:
                return is_left ? slope / right : slope * (step.here(step.result) / -right);
            case nodes::binary::maximum:
                return is_left ? ml::select(left > right, slope, zero)
                               : ml::select(left > right, zero, slope);
            case nodes::binary::minimum:
                return is_left ? ml::select(left < right, slope, zero)
                               : ml::select(left < right, zero, slope);
            }

            std::unreachable();
        }

        auto pull([[maybe_unused]] nodes::comparison node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        auto pull([[maybe_unused]] const nodes::select& node, const step& step) -> std::optional<ml::array> {
            const auto& condition = step.inputs[0];
            const auto slope = step.here(step.slope);
            const auto zero = step.here(0);

            return step.input == 1 ? ml::select(condition, slope, zero) : ml::select(condition, zero, slope);
        }

        auto pull([[maybe_unused]] const nodes::convert& node, const step& step) -> std::optional<ml::array> {
            return slope_dtype(step.inputs[0].dtype()).transform([&](ml::dtype dtype) -> ml::array {
                return ml::convert(step.slope, dtype, step.location);
            });
        }

        auto pull(const nodes::reduce& node, const step& step) -> std::optional<ml::array> {
            const auto& input = step.inputs[0];
            if (node.kind == nodes::reduction::sum) {
                return ml::broadcast(step.slope, input.shape(), step.location);
            }

            const auto dtype = step.slope.dtype();
            const auto wide = detail::widened(dtype);
            const auto axes = node.axes | std::views::transform([](std::uint32_t axis) -> std::int32_t {
                                  return static_cast<std::int32_t>(axis);
                              }) |
                              std::ranges::to<std::vector>();
            const auto ties = ml::equal(step.here(input), step.result);
            const auto count = ml::sum(ml::convert(ties, wide, step.location), axes, step.location);
            const auto share = step.here(ml::convert(step.slope, wide, step.location)) / count;

            return ml::select(ties, step.here(ml::convert(share, dtype, step.location)), 0);
        }

        auto pull([[maybe_unused]] const nodes::matmul& node, const step& step) -> std::optional<ml::array> {
            if (step.slope.error()) {
                return step.slope;
            }

            const auto dtype = step.slope.dtype();
            const auto is_left = step.input == 0;
            const auto other = detail::turned(ml::convert(step.inputs[is_left ? 1 : 0], dtype, step.location),
                                              step.location);
            auto sides = is_left ? std::vector{step.slope, other} : std::vector{other, step.slope};

            return operation::make(nodes::matmul{.is_slope = true}, std::move(sides), dtype,
                                   step.inputs[step.input].shape(), step.location);
        }

        template <typename NodeType>
        auto pull_role(NodeType node, const step& step, std::vector<ml::array> others) -> ml::array {
            if (step.slope.error()) {
                return step.slope;
            }

            const auto target = std::uint64_t{std::to_underlying(node.target)};
            const auto wanted = step.input < target ? step.input : step.input + 1;
            const auto place = wanted < target ? target - 1 : target;
            others.insert(std::next(others.begin(), static_cast<std::ptrdiff_t>(place)), step.slope);
            node.target = static_cast<nodes::role>(wanted);

            const auto& input = step.inputs[step.input];
            return operation::make(node, std::move(others), *slope_dtype(input.dtype()), input.shape(),
                                   step.location);
        }

        auto pull(nodes::convolve node, const step& step) -> std::optional<ml::array> {
            if (step.input == 2) {
                return ml::reshape(ml::sum(step.slope, {0, 2, 3}, step.location), step.inputs[2].shape(),
                                   step.location);
            }

            node.is_slope = true;
            const auto& other = step.inputs[1 - step.input];
            return pull_role(node, step, {ml::convert(other, *slope_dtype(other.dtype()), step.location)});
        }

        auto pull(nodes::max_pool node, const step& step) -> std::optional<ml::array> {
            if (step.slope.error()) {
                return step.slope;
            }

            const auto& input = step.inputs[step.input];
            node.target = node.target == nodes::role::first ? nodes::role::second : nodes::role::first;

            return operation::make(node, {step.slope, ml::detach(step.inputs.back(), step.location)},
                                   input.dtype(), input.shape(), step.location);
        }

        auto pull(const nodes::resize& node, const step& step) -> std::optional<ml::array> {
            return pull_role(node, step, {});
        }

        auto pull(const nodes::sample& node, const step& step) -> std::optional<ml::array> {
            if (node.target == nodes::role::second) {
                return operation::failed(rei::error{
                    ml::error_code::no_kernel,
                    "gradients of sample: its slope for the positions has no gradient of its own",
                    step.location,
                });
            }

            const auto& positions = step.inputs[1];
            return step.input == 0 ? pull_role(node, step, {positions})
                                   : pull_role(node, step, {step.inputs[0], positions});
        }

        auto inside_the_table(const step& step, std::uint64_t rows) -> ml::array {
            const auto& indices = step.inputs[1];
            auto extents = std::ranges::to<std::vector>(indices.shape().extents());
            extents.resize(step.slope.shape().extents().size(), 1);
            const auto places = step.here(ml::reshape(indices, ml::shape{std::move(extents)}, step.location));
            const auto none = ml::operand{0, step.location};

            const auto from_zero = indices.dtype() == ml::dtype::int32
                                       ? ml::select(places < 0, none, step.slope)
                                       : ml::array{step.slope};
            return rows > std::numeric_limits<std::int32_t>::max()
                       ? from_zero
                       : ml::select(places < rows, from_zero, none);
        }

        auto pull(const nodes::take& node, const step& step) -> std::optional<ml::array> {
            if (step.slope.error()) {
                return step.slope;
            }

            const auto is_lookup = node.target == nodes::role::result;
            const auto& input = step.inputs[0];
            const auto& indices = step.inputs[1];
            const auto slope = is_lookup && !node.is_checked
                                   ? inside_the_table(step, input.shape().extents()[0])
                                   : step.slope;

            return operation::make(
                nodes::take{
                    .target = is_lookup ? nodes::role::first : nodes::role::result,
                    .is_checked = node.is_checked,
                },
                {slope, indices}, *slope_dtype(input.dtype()), input.shape(), step.location);
        }

        auto pull([[maybe_unused]] const nodes::broadcast& node, const step& step)
            -> std::optional<ml::array> {
            const auto& shape = step.inputs[0].shape();
            const auto given = shape.extents();
            const auto extents = step.result.shape().extents();
            const auto added = extents.size() - given.size();

            auto axes = ml::axes{};
            for (auto axis = 0uz; axis < extents.size(); axis++) {
                if (axis < added || given[axis - added] != extents[axis]) {
                    axes.push_back(static_cast<std::int32_t>(axis));
                }
            }

            return ml::reshape(ml::sum(step.slope, axes, step.location), shape, step.location);
        }

        auto pull([[maybe_unused]] const nodes::reshape& node, const step& step) -> std::optional<ml::array> {
            return ml::reshape(step.slope, step.inputs[0].shape(), step.location);
        }

        auto pull(const nodes::transpose& node, const step& step) -> std::optional<ml::array> {
            auto inverse = ml::axes(node.order.size());
            for (auto axis = 0uz; axis < inverse.size(); axis++) {
                inverse[node.order[axis]] = static_cast<std::int32_t>(axis);
            }

            return ml::transpose(step.slope, inverse, step.location);
        }

        auto pull([[maybe_unused]] const nodes::slice& node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        auto pull(const nodes::concatenate& node, const step& step) -> std::optional<ml::array> {
            auto begin = std::uint64_t{};
            for (const auto& before : step.inputs.first(step.input)) {
                begin += before.shape().extents()[node.axis];
            }

            const auto extent = step.inputs[step.input].shape().extents()[node.axis];
            return ml::slice(step.slope, static_cast<std::int32_t>(node.axis),
                             {.begin = begin, .end = begin + extent}, step.location);
        }

        auto pull([[maybe_unused]] const nodes::detach& node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        auto pull([[maybe_unused]] const nodes::kernel& node, [[maybe_unused]] const step& step)
            -> std::optional<ml::array> {
            return std::nullopt;
        }

        struct cutout {
            std::uint32_t axis;
            ml::range range;
            ml::array slope;
        };

        struct reached {
            ml::array array;
            std::vector<ml::array> inputs;
            std::shared_ptr<const ml::kernel> kernel;
            bool is_wanted{false};
            std::optional<ml::array> slope;
            std::vector<cutout> cutouts{};
        };

        auto added(const std::optional<ml::array>& known, const ml::array& more,
                   std::source_location location) -> ml::array {
            return known ? ml::operand{*known, location} + ml::operand{more, location} : more;
        }

        auto join_cutouts(reached& place, std::source_location location) -> void {
            std::ranges::stable_sort(place.cutouts, {}, [](const cutout& each) -> auto {
                return std::tuple{each.axis, each.range.begin, each.range.end};
            });

            while (!place.cutouts.empty()) {
                const auto axis = place.cutouts.front().axis;
                const auto dtype = place.cutouts.front().slope.dtype();
                auto extents = std::ranges::to<std::vector>(place.array.shape().extents());
                const auto whole = extents[axis];

                auto row = std::vector<ml::array>{};
                auto overlapping = std::vector<cutout>{};
                auto last = ml::range{};
                const auto fill_up_to = [&](std::uint64_t end) -> void {
                    if (end > last.end) {
                        extents[axis] = end - last.end;
                        row.push_back(ml::full(ml::shape{extents}, 0, dtype, location));
                    }
                };

                for (const auto& each : place.cutouts) {
                    const auto [begin, end] = each.range;
                    if (each.axis == axis && begin >= last.end) {
                        fill_up_to(begin);
                        row.push_back(each.slope);
                        last = each.range;
                    } else if (each.axis == axis && begin == last.begin && end == last.end) {
                        row.back() = added(row.back(), each.slope, location);
                    } else {
                        overlapping.push_back(each);
                    }
                }
                fill_up_to(whole);

                const auto joined = ml::concatenate(row, static_cast<std::int32_t>(axis), location);
                place.slope = added(place.slope, joined, location);
                place.cutouts = std::move(overlapping);
            }
        }

        auto takes_slope(const detail::node& node, const ml::array& input) -> bool {
            return !std::holds_alternative<nodes::detach>(node) && slope_dtype(input.dtype()).has_value();
        }

        class reached_arrays {
          private:
            std::vector<reached> m_all{};
            detail::places m_places{};

          public:
            explicit reached_arrays(const ml::array& loss) {
                auto walk = detail::walk{};
                walk.add(loss);
                auto next = 0uz;
                while (next < walk.order.size()) {
                    const auto& source = operation::of(walk.order[next]);
                    for (const auto& input : source.inputs()) {
                        if (takes_slope(source.node(), input)) {
                            walk.add(input);
                        }
                    }
                    next++;
                }
                walk.sort();

                m_places = std::move(walk.places);
                m_all.reserve(walk.order.size());
                for (auto& array : walk.order) {
                    const auto& source = operation::of(array);
                    const auto* const own = std::get_if<nodes::kernel>(&source.node());
                    m_all.push_back({
                        .array = std::move(array),
                        .inputs = std::ranges::to<std::vector>(source.inputs()),
                        .kernel = own != nullptr ? own->kernel : nullptr,
                    });
                }
            }

            [[nodiscard]] auto all() -> std::span<reached> { return m_all; }

            [[nodiscard]] auto find(const ml::array& array)
                -> std::optional<std::reference_wrapper<reached>> {
                return m_places.find(operation::id_of(array))
                    .transform(
                        [&](std::uint32_t place) -> std::reference_wrapper<reached> { return m_all[place]; });
            }
        };

        auto pull_own(const reached& place, reached_arrays& graph, std::source_location location) -> void {
            const auto& array = place.array;
            const auto& inputs = place.inputs;
            const auto& name = place.kernel->name;
            const auto outputs = operation::results_of(array);
            const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
                return operation::failed(
                    rei::error{code, std::format("gradients of {}: {}", name, reason), location});
            };

            auto slopes = std::vector<ml::array>{};
            for (const auto& output : outputs) {
                const auto found = graph.find(output);
                const auto dtype = slope_dtype(output.dtype()).value_or(ml::dtype::float32);
                slopes.push_back(found && found->get().slope ? *found->get().slope
                                                             : ml::full(output.shape(), 0, dtype, location));
            }

            auto given = std::optional<std::vector<std::optional<ml::array>>>{};
            if (place.kernel->gradient) {
                given = place.kernel->gradient(inputs, outputs, slopes);
            }
            for (auto i = 0uz; i < inputs.size(); i++) {
                const auto dtype = slope_dtype(inputs[i].dtype());
                const auto target = graph.find(inputs[i]);
                if (!dtype || !target || !target->get().is_wanted) {
                    continue;
                }

                auto slope = std::optional<ml::array>{};
                if (!given) {
                    slope = refuse(ml::error_code::no_kernel, "it was given no gradient");
                } else if (given->size() != inputs.size()) {
                    slope = refuse(ml::error_code::invalid_argument,
                                   std::format("its gradient gives {} slopes for {} inputs", given->size(),
                                               inputs.size()));
                } else if (!(*given)[i]) {
                    slope = refuse(ml::error_code::no_kernel,
                                   std::format("its gradient gives none for input {}", i));
                } else if (const auto& own = *(*given)[i];
                           !own.error() && (own.dtype() != *dtype || own.shape() != inputs[i].shape())) {
                    slope = refuse(ml::error_code::shape_mismatch,
                                   std::format("its gradient gives {} {} for input {}, {} {}", own.dtype(),
                                               own.shape(), i, inputs[i].dtype(), inputs[i].shape()));
                } else {
                    slope = own;
                }
                target->get().slope = added(target->get().slope, *slope, location);
            }
        }
    } // namespace

    auto gradients(const ml::array& loss, std::initializer_list<ml::array> parameters,
                   std::source_location location) -> std::vector<ml::array> {
        return ml::gradients(loss, std::span{parameters.begin(), parameters.size()}, location);
    }

    auto gradients(const ml::array& loss, std::span<const ml::array> parameters,
                   std::source_location location) -> std::vector<ml::array> {
        auto slopes = std::vector<ml::array>(parameters.size(), loss);
        if (loss.error()) {
            return slopes;
        }

        const auto refuse = [&](std::string_view reason) -> ml::array {
            return operation::failed(rei::error{
                ml::error_code::invalid_argument,
                std::format("gradients of {} {}: {}", loss.dtype(), loss.shape(), reason),
                location,
            });
        };
        const auto dtype = slope_dtype(loss.dtype());
        if (!dtype || loss.shape().elements() != 1) {
            std::ranges::fill(slopes, refuse("the loss has to be one number of a floating element type"));
            return slopes;
        }

        auto graph = reached_arrays{loss};
        auto oldest = std::numeric_limits<std::uint64_t>::max();
        for (const auto& parameter : parameters) {
            oldest = std::min(oldest, operation::id_of(operation::results_of(parameter).back()));

            if (const auto found = graph.find(parameter)) {
                found->get().is_wanted = true;
            }
        }

        for (auto& place : graph.all()) {
            const auto& source = operation::of(place.array);
            const auto is_constant = operation::id_of(place.array) <= oldest ||
                                     std::holds_alternative<nodes::detach>(source.node());

            if (source.let_go() && !place.is_wanted && !is_constant) {
                std::ranges::fill(
                    slopes, refuse(std::format(
                                "the {} at {}:{} was evaluated before, so what it was computed from is gone; "
                                "ask for gradients first, or detach it",
                                detail::name_of(source.node()), source.location().file_name(),
                                source.location().line())));
                return slopes;
            }

            for (const auto& input : place.inputs) {
                place.is_wanted = place.is_wanted ||
                                  (takes_slope(source.node(), input) && graph.find(input)->get().is_wanted);
            }
        }

        graph.find(loss)->get().slope = ml::full(loss.shape(), 1, *dtype, location);
        for (auto& place : graph.all() | std::views::reverse) {
            if (!place.is_wanted) {
                continue;
            }

            join_cutouts(place, location);
            const auto& source = operation::of(place.array);
            const auto& inputs = place.inputs;
            if (place.kernel) {
                const auto results = operation::results_of(place.array);
                const auto first = std::ranges::find_if(
                    results, [&](const ml::array& result) -> bool { return graph.find(result).has_value(); });
                if (operation::id_of(*first) == operation::id_of(place.array)) {
                    pull_own(place, graph, location);
                }
                continue;
            }
            for (auto i = 0uz; i < inputs.size(); i++) {
                if (!takes_slope(source.node(), inputs[i])) {
                    continue;
                }

                auto& target = graph.find(inputs[i])->get();
                if (!target.is_wanted) {
                    continue;
                }

                if (const auto* const slice = std::get_if<nodes::slice>(&source.node())) {
                    const auto end = slice->begin + place.array.shape().extents()[slice->axis];
                    target.cutouts.push_back({
                        .axis = slice->axis,
                        .range = {.begin = slice->begin, .end = end},
                        .slope = *place.slope,
                    });
                    continue;
                }

                const auto step = ml::step{
                    .inputs = inputs,
                    .input = i,
                    .result = place.array,
                    .slope = *place.slope,
                    .location = location,
                };
                const auto slope =
                    std::visit([&](const auto& node) -> std::optional<ml::array> { return pull(node, step); },
                               source.node());
                target.slope = added(target.slope, *slope, location);
            }
        }

        for (auto i = 0uz; i < parameters.size(); i++) {
            const auto& parameter = parameters[i];
            const auto found = graph.find(parameter);

            if (parameter.error()) {
                slopes[i] = parameter;
            } else if (found) {
                slopes[i] = *found->get().slope;
            } else {
                slopes[i] = refuse(std::format("it does not depend on parameter {}, {} {}, or only through "
                                               "detach, a comparison or integers",
                                               i, parameter.dtype(), parameter.shape()));
            }
        }

        return slopes;
    }

    auto gradients(const ml::array& loss, const ml::parameters& parameters, std::source_location location)
        -> std::vector<ml::array> {
        const auto trained = parameters.trained();
        if (const auto shared = detail::shared_by_two(trained); shared && !loss.error()) {
            return {
                trained.size(),
                operation::failed(rei::error{
                    ml::error_code::invalid_argument,
                    std::format("gradients: {}", *shared),
                    location,
                }),
            };
        }

        const auto arrays = trained |
                            std::views::transform([](const ml::parameters::entry& entry) -> const ml::array& {
                                return entry.array;
                            }) |
                            std::ranges::to<std::vector<ml::array>>();

        return ml::gradients(loss, arrays, location);
    }
} // namespace rei::ml
