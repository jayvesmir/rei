#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::detail {
    namespace {
        constexpr auto max_rank = 8uz;
        constexpr auto max_elements = std::numeric_limits<std::uint64_t>::max() / 64;

        constinit auto next_id = std::atomic<std::uint64_t>{};
        constinit auto host_values = std::mutex{};

        constexpr auto function_names = std::to_array<std::string_view>({
            "exp",
            "log",
            "sqrt",
            "reciprocal",
            "tanh",
            "sigmoid",
            "relu",
            "leaky_relu",
            "absolute",
        });
        constexpr auto binary_names = std::to_array<std::string_view>({
            "add",
            "subtract",
            "multiply",
            "divide",
            "maximum",
            "minimum",
        });
        constexpr auto comparison_names = std::to_array<std::string_view>({
            "equal",
            "not_equal",
            "less",
            "less_equal",
        });
        constexpr auto node_names = std::to_array<std::string_view>({
            "array",   "full",      "random",   "unary",       "binary", "comparison", "select", "convert",
            "reduce",  "matmul",    "convolve", "max_pool",    "resize", "sample",     "take",   "broadcast",
            "reshape", "transpose", "slice",    "concatenate", "detach", "kernel",
        });

        static_assert(function_names.size() == std::to_underlying(nodes::function::absolute) + 1uz);
        static_assert(binary_names.size() == std::to_underlying(nodes::binary::minimum) + 1uz);
        static_assert(comparison_names.size() == std::to_underlying(nodes::comparison::less_equal) + 1uz);
        static_assert(node_names.size() == std::variant_size_v<detail::node>);
    } // namespace

    auto name_of(const detail::node& node) noexcept -> std::string_view {
        if (const auto* const unary = std::get_if<nodes::unary>(&node)) {
            return function_names[std::to_underlying(unary->function)];
        }
        if (const auto* const binary = std::get_if<nodes::binary>(&node)) {
            return binary_names[std::to_underlying(*binary)];
        }
        if (const auto* const comparison = std::get_if<nodes::comparison>(&node)) {
            return comparison_names[std::to_underlying(*comparison)];
        }
        if (const auto* const random = std::get_if<nodes::random>(&node)) {
            return random->distribution == nodes::distribution::uniform ? "uniform" : "normal";
        }
        if (const auto* const reduce = std::get_if<nodes::reduce>(&node)) {
            return reduce->kind == nodes::reduction::sum ? "sum" : "max";
        }
        if (const auto* const own = std::get_if<nodes::kernel>(&node)) {
            return own->kernel->name;
        }

        return node_names[node.index()];
    }

    auto error_of(const ml::array& array, std::error_code code, std::string_view reason) -> rei::error {
        const auto& source = operation::of(array);
        const auto described = [](const ml::array& each) -> std::string {
            return std::format("{} {}", each.dtype(), each.shape());
        };
        const auto operands = source.inputs().empty() ? described(array)
                                                      : source.inputs() | std::views::transform(described) |
                                                            std::views::join_with(std::string_view{" and "}) |
                                                            std::ranges::to<std::string>();

        return rei::error{
            code,
            std::format("{} of {}: {}", name_of(source.node()), operands, reason),
            source.location(),
        };
    }

    operation::operation(detail::node node, std::vector<ml::array> inputs,
                         std::vector<detail::output> outputs, std::optional<rei::error> error,
                         std::source_location location)
        : m_id(next_id.fetch_add(outputs.size(), std::memory_order_relaxed)), m_node(std::move(node)),
          m_inputs(std::move(inputs)), m_outputs(std::move(outputs)), m_error(std::move(error)),
          m_location(location) {}

    operation::~operation() {
        struct remains {
            std::vector<ml::array> inputs{};
            std::vector<std::shared_ptr<const ml::kernel>> kernels{};
        };
        constinit static thread_local auto outermost = std::optional<std::reference_wrapper<remains>>{};

        const auto leave_to = [&](remains& left) -> void {
            left.inputs.append_range(m_inputs | std::views::as_rvalue);
            if (auto* const own = std::get_if<nodes::kernel>(&m_node)) {
                left.kernels.push_back(std::move(own->kernel));
            }
        };
        if (outermost) {
            leave_to(*outermost);
            return;
        }

        auto dropped = remains{};
        leave_to(dropped);
        outermost = dropped;
        while (!dropped.inputs.empty() || !dropped.kernels.empty()) {
            if (dropped.inputs.empty()) {
                const auto last = std::move(dropped.kernels.back());
                dropped.kernels.pop_back();
            } else {
                const auto last = std::move(dropped.inputs.back());
                dropped.inputs.pop_back();
            }
        }
        outermost.reset();
    }

    auto operation::make(detail::node node, std::vector<ml::array> inputs, ml::dtype dtype, ml::shape shape,
                         std::source_location location) -> ml::array {
        auto outputs = std::vector<detail::output>{};
        outputs.push_back({.dtype = dtype, .shape = std::move(shape)});

        return make(std::move(node), std::move(inputs), std::move(outputs), location).front();
    }

    auto operation::make(detail::node node, std::vector<ml::array> inputs,
                         std::vector<detail::output> outputs, std::source_location location)
        -> std::vector<ml::array> {
        const auto count = outputs.size();
        const auto source = std::make_shared<detail::operation>(std::move(node), std::move(inputs),
                                                                std::move(outputs), std::nullopt, location);

        auto made = std::vector<ml::array>{};
        for (auto i = std::uint32_t{}; i < count; i++) {
            made.push_back(ml::array{source, i});
        }

        for (const auto& array : made) {
            const auto dtype = array.dtype();
            const auto& shape = array.shape();
            const auto elements = shape.elements();
            auto refusal = std::optional<std::pair<ml::error_code, std::string>>{};
            if (ml::bits(dtype) < 8) {
                refusal = {ml::error_code::no_kernel,
                           std::format("no kernel takes the {} bits of a {}", ml::bits(dtype), dtype)};
            } else if (shape.extents().size() > max_rank) {
                refusal = {ml::error_code::too_large,
                           std::format("{} has more than {} axes", shape, max_rank)};
            } else if (std::ranges::contains(shape.extents(), std::uint64_t{})) {
                refusal = {ml::error_code::invalid_argument, std::format("{} has no elements", shape)};
            } else if (!elements || *elements > max_elements) {
                refusal = {ml::error_code::too_large,
                           std::format("the size of {} does not fit 64 bits", shape)};
            }
            if (refusal) {
                return {count, failed(error_of(array, refusal->first, refusal->second))};
            }
        }

        return made;
    }

    auto operation::failed(rei::error error) -> ml::array {
        const auto location = error.location();

        return ml::array{
            std::make_shared<detail::operation>(nodes::leaf{}, std::vector<ml::array>{},
                                                std::vector<detail::output>(1), std::move(error), location),
            0,
        };
    }

    auto operation::of(const ml::array& array) noexcept -> detail::operation& {
        return *array.m_source;
    }

    auto operation::output_of(const ml::array& array) noexcept -> detail::output& {
        return array.m_source->m_outputs[array.m_output];
    }

    auto operation::id_of(const ml::array& array) noexcept -> std::uint64_t {
        return array.m_source->m_id + array.m_output;
    }

    auto operation::references_to(const ml::array& array) noexcept -> std::size_t {
        return static_cast<std::size_t>(array.m_source.use_count());
    }

    auto operation::results_of(const ml::array& array) -> std::vector<ml::array> {
        const auto& source = array.m_source;

        return std::views::iota(0U, static_cast<std::uint32_t>(source->m_outputs.size())) |
               std::views::transform(
                   [&](std::uint32_t output) -> ml::array { return ml::array{source, output}; }) |
               std::ranges::to<std::vector>();
    }

    auto operation::node() const noexcept -> const detail::node& {
        return m_node;
    }

    auto operation::inputs() const noexcept -> std::span<const ml::array> {
        return m_inputs;
    }

    auto operation::error() const noexcept -> const std::optional<rei::error>& {
        return m_error;
    }

    auto operation::location() const noexcept -> std::source_location {
        return m_location;
    }

    auto operation::let_go() const noexcept -> bool {
        return m_let_go;
    }

    auto operation::hold_host_values() -> std::unique_lock<std::mutex> {
        return std::unique_lock{host_values};
    }

    auto operation::settle(std::vector<std::any> values) -> void {
        {
            const auto lock = std::scoped_lock{host_values};
            for (auto [output, value] : std::views::zip(m_outputs, values)) {
                std::swap(output.value, value);
            }
        }

        if (!m_inputs.empty()) {
            m_let_go = true;
            m_inputs = std::vector<ml::array>{};
        }
        if (auto* const own = std::get_if<nodes::kernel>(&m_node)) {
            own->kernel =
                std::make_shared<const ml::kernel>(ml::kernel{.source = {}, .name = own->kernel->name});
        }
    }

    auto reachable(std::span<const ml::array> from) -> std::vector<ml::array> {
        auto found = std::vector<ml::array>{};
        auto seen = std::unordered_set<std::uint64_t>{};
        auto waiting = std::ranges::to<std::vector>(from);

        while (!waiting.empty()) {
            const auto array = std::move(waiting.back());
            waiting.pop_back();

            if (seen.insert(operation::id_of(array)).second) {
                const auto& source = operation::of(array);
                waiting.append_range(source.inputs());
                if (std::holds_alternative<nodes::kernel>(source.node())) {
                    waiting.append_range(operation::results_of(array));
                }
                found.push_back(array);
            }
        }

        std::ranges::sort(found, {}, &operation::id_of);
        return found;
    }
} // namespace rei::ml::detail
