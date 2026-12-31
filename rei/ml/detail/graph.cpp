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
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::detail {
    namespace {
        constexpr auto max_elements = std::numeric_limits<std::uint64_t>::max() / 64;
        constexpr auto alone = std::uint64_t{1} << 63U;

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
            "sin",
            "cos",
            "floor",
            "round",
            "erf",
        });
        constexpr auto binary_names = std::to_array<std::string_view>({
            "add",
            "subtract",
            "multiply",
            "divide",
            "maximum",
            "minimum",
            "power",
        });
        constexpr auto comparison_names = std::to_array<std::string_view>({
            "equal",
            "not_equal",
            "less",
            "less_equal",
        });
        constexpr auto node_names = std::to_array<std::string_view>({
            "array",   "full",      "random",   "unary",     "binary", "comparison",  "select", "convert",
            "reduce",  "matmul",    "convolve", "max_pool",  "resize", "sample",      "take",   "argsort",
            "arrange", "broadcast", "reshape",  "transpose", "slice",  "concatenate", "detach", "kernel",
        });

        static_assert(function_names.size() == std::to_underlying(nodes::function::erf) + 1uz);
        static_assert(binary_names.size() == std::to_underlying(nodes::binary::power) + 1uz);
        static_assert(comparison_names.size() == std::to_underlying(nodes::comparison::less_equal) + 1uz);
        static_assert(node_names.size() == std::variant_size_v<detail::node>);

        auto refusal_of(const ml::array& array) -> std::optional<rei::error> {
            const auto dtype = array.dtype();
            const auto& shape = array.shape();
            const auto refuse = [&](ml::error_code code, std::string_view reason) -> rei::error {
                return detail::error_of(array, code, reason);
            };

            if (ml::bits(dtype) < 8) {
                return refuse(ml::error_code::no_kernel,
                              std::format("no kernel takes the {} bits of a {}", ml::bits(dtype), dtype));
            }
            if (shape.extents().size() > max_rank) {
                return refuse(ml::error_code::too_large,
                              std::format("{} has more than {} axes", shape, max_rank));
            }
            if (std::ranges::contains(shape.extents(), std::uint64_t{})) {
                return refuse(ml::error_code::invalid_argument, std::format("{} has no elements", shape));
            }
            if (const auto elements = shape.elements(); !elements || *elements > max_elements) {
                return refuse(ml::error_code::too_large,
                              std::format("the size of {} does not fit 64 bits", shape));
            }

            return std::nullopt;
        }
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

    auto error_of(const ml::array& array, const rei::error& error) -> rei::error {
        return detail::error_of(array, error.code(), error.detail());
    }

    auto first_failed(std::span<const ml::array> arrays) -> std::optional<ml::array> {
        const auto found = std::ranges::find_if(
            arrays, [](const ml::array& array) -> bool { return array.error().has_value(); });

        return found == arrays.end() ? std::nullopt : std::optional{*found};
    }

    operation::operation(detail::node node, std::vector<ml::array> inputs, detail::output output,
                         std::source_location location) noexcept
        : m_id(next_id.fetch_add(1, std::memory_order_relaxed)), m_node(std::move(node)),
          m_inputs(std::move(inputs)), m_first_output(std::move(output)), m_location(location) {}

    operation::operation(detail::node node, std::vector<ml::array> inputs,
                         std::vector<detail::output> outputs, std::source_location location)
        : m_id(next_id.fetch_add(outputs.size(), std::memory_order_relaxed)), m_node(std::move(node)),
          m_inputs(std::move(inputs)), m_first_output(std::move(outputs.front())), m_location(location) {
        outputs.erase(outputs.begin());
        m_more_outputs = std::move(outputs);
    }

    operation::operation(rei::error error)
        : m_id(next_id.fetch_add(1, std::memory_order_relaxed)), m_node(nodes::leaf{}),
          m_error(std::move(error)), m_location(m_error->location()) {}

    operation::~operation() {
        struct remains {
            std::vector<ml::array> inputs{};
            std::vector<std::shared_ptr<const ml::kernel>> kernels{};
        };
        constinit static thread_local auto outermost = std::optional<std::reference_wrapper<remains>>{};

        auto* const own = std::get_if<nodes::kernel>(&m_node);
        if (outermost) {
            auto& left = outermost->get();
            left.inputs.append_range(m_inputs | std::views::as_rvalue);
            if (own != nullptr) {
                left.kernels.push_back(std::move(own->kernel));
            }
            return;
        }

        auto dropped = remains{};
        outermost = dropped;
        m_inputs.clear();
        if (own != nullptr) {
            own->kernel.reset();
        }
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
        auto made = ml::array{
            std::make_shared<detail::operation>(std::move(node), std::move(inputs),
                                                detail::output{.dtype = dtype, .shape = std::move(shape)},
                                                location),
            0,
        };
        if (auto refusal = refusal_of(made)) {
            return failed(std::move(*refusal));
        }

        return made;
    }

    auto operation::make(detail::node node, std::vector<ml::array> inputs,
                         std::vector<detail::output> outputs, std::source_location location)
        -> std::vector<ml::array> {
        const auto count = outputs.size();
        if (count == 0) {
            return {};
        }

        const auto source = std::make_shared<detail::operation>(std::move(node), std::move(inputs),
                                                                std::move(outputs), location);

        auto made = std::vector<ml::array>{};
        for (auto i = std::uint32_t{}; i < count; i++) {
            made.push_back(ml::array{source, i});
        }

        for (const auto& array : made) {
            if (auto refusal = refusal_of(array)) {
                return {count, failed(std::move(*refusal))};
            }
        }

        return made;
    }

    auto operation::failed(rei::error error) -> ml::array {
        return ml::array{std::make_shared<detail::operation>(std::move(error)), 0};
    }

    auto operation::failed(const rei::error& error, std::source_location location) -> ml::array {
        return failed(rei::error{error.code(), error.detail(), location});
    }

    auto operation::references_to(const ml::array& array) noexcept -> std::size_t {
        return static_cast<std::size_t>(array.m_source.use_count());
    }

    auto operation::results_of(const ml::array& array) -> std::vector<ml::array> {
        const auto& source = array.m_source;

        return std::views::iota(0U, static_cast<std::uint32_t>(source->m_more_outputs.size() + 1)) |
               std::views::transform(
                   [&](std::uint32_t output) -> ml::array { return ml::array{source, output}; }) |
               std::ranges::to<std::vector>();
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
        auto inputs = std::vector<ml::array>{};
        auto kernel = std::shared_ptr<const ml::kernel>{};
        {
            const auto lock = std::scoped_lock{host_values};
            std::swap(m_first_output.value, values.front());
            for (auto [output, value] : std::views::zip(m_more_outputs, values | std::views::drop(1))) {
                std::swap(output.value, value);
            }

            m_let_go = m_let_go || !m_inputs.empty();
            inputs.swap(m_inputs);
            if (auto* const own = std::get_if<nodes::kernel>(&m_node)) {
                kernel = std::exchange(own->kernel, std::make_shared<const ml::kernel>(
                                                        ml::kernel{.source = {}, .name = own->kernel->name}));
            }
        }
    }

    claims::claims(std::uint64_t engine, bool shares_leaves) noexcept
        : m_owner(alone | engine), m_shares_leaves(shares_leaves) {}

    claims::~claims() {
        for (const auto& each : m_claimed) {
            auto& users = each.get();
            if (users.load(std::memory_order_relaxed) == m_owner) {
                users.store(0, std::memory_order_release);
            } else {
                users.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    auto claims::take(detail::operation& source) -> bool {
        auto& users = source.users();
        const auto shares = m_shares_leaves && std::holds_alternative<nodes::leaf>(source.node());

        auto now = std::uint64_t{};
        while (!users.compare_exchange_weak(now, shares ? now + 1 : m_owner, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
            if (now == m_owner) {
                return true;
            }
            if (now != 0 && (!shares || now >= alone)) {
                return false;
            }
        }
        m_claimed.emplace_back(users);

        return true;
    }

    auto walk::add(const ml::array& array) -> void {
        if (places.add(operation::id_of(array))) {
            order.push_back(array);
        }
    }

    auto walk::sort() -> void {
        auto found = std::exchange(order, {});
        order.reserve(found.size());
        for (const auto place : places.sort()) {
            order.push_back(std::move(found[place]));
        }
    }

    auto walk_from(std::span<const ml::array> arrays, std::optional<detail::claims> claims) -> detail::walk {
        auto walk = detail::walk{.claims = std::move(claims)};
        const auto add = [&](const ml::array& array) -> void { walk.add(array); };

        std::ranges::for_each(arrays, add);
        auto next = 0uz;
        while (next < walk.order.size()) {
            auto& source = operation::of(walk.order[next]);
            if (walk.claims && !walk.claims->take(source)) {
                walk.refused = walk.order[next];
                return walk;
            }

            std::ranges::for_each(source.inputs(), add);
            if (std::holds_alternative<nodes::kernel>(source.node())) {
                std::ranges::for_each(operation::results_of(walk.order[next]), add);
            }
            next++;
        }
        walk.sort();

        return walk;
    }

    auto reachable(std::span<const ml::array> from) -> std::vector<ml::array> {
        return detail::walk_from(from).order;
    }
} // namespace rei::ml::detail
