#include "rei/ml/backend/neural/text.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/sums.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend::neural {
    namespace {
        using ml::detail::operation;

        constexpr auto most_steps_of_a_constant = 32U;
        constexpr auto bytes_of_a_line = std::uint64_t{64};

        auto is_number(const ml::array& operand) -> bool {
            return !operand.evaluated() && std::holds_alternative<nodes::full>(operation::of(operand).node());
        }

        auto unrepeated(const ml::array& operand) -> const ml::array& {
            const auto& source = operation::of(operand);
            const auto is_repeated =
                !operand.evaluated() && std::holds_alternative<nodes::broadcast>(source.node());

            return is_repeated ? source.inputs().front() : operand;
        }

        auto is_made_of_weights(const ml::array& array, std::uint32_t& steps_left) -> bool {
            if (array.evaluated()) {
                return neural::is_weight(array);
            }

            const auto& source = operation::of(array);
            const auto is_known = std::visit(
                []<typename NodeType>(const NodeType&) -> bool {
                    return std::same_as<NodeType, nodes::full> || std::same_as<NodeType, nodes::unary> ||
                           std::same_as<NodeType, nodes::binary> || std::same_as<NodeType, nodes::convert> ||
                           std::same_as<NodeType, nodes::reshape> ||
                           std::same_as<NodeType, nodes::broadcast> || std::same_as<NodeType, nodes::detach>;
                },
                source.node());
            if (!is_known || steps_left == 0) {
                return false;
            }

            steps_left--;
            return std::ranges::all_of(source.inputs(), [&](const ml::array& input) -> bool {
                return is_made_of_weights(input, steps_left);
            });
        }

        auto add_origin(const ml::array& array, std::string& text) -> void {
            if (array.evaluated()) {
                std::format_to(std::back_inserter(text), "#{}", operation::id_of(array));
                return;
            }

            const auto& source = operation::of(array);
            std::format_to(std::back_inserter(text), "({} {} {}", ml::detail::name_of(source.node()),
                           array.dtype(), array.shape());
            if (const auto* const number = std::get_if<nodes::full>(&source.node())) {
                std::format_to(std::back_inserter(text), " {}", number->bits);
            }
            if (const auto* const unary = std::get_if<nodes::unary>(&source.node())) {
                std::format_to(std::back_inserter(text), " {} {}", std::to_underlying(unary->precision),
                               unary->parameter);
            }
            for (const auto& input : source.inputs()) {
                add_origin(input, text);
            }
            text += ')';
        }

        auto as_half(double number) -> std::string {
            const auto given =
                ml::tensor_view::make(ml::dtype::float64, {}, std::as_bytes(std::span{&number, 1}));
            const auto half = ml::convert(*given, ml::dtype::float16);
            const auto wide = ml::convert(half->view(), ml::dtype::float64);
            const auto rounded = wide->values<double>()->front();

            return std::format("{}0x{:a}", std::signbit(rounded) ? "-" : "", std::abs(rounded));
        }

        auto has_an_added_constant(const backend::plan& plan, std::size_t index) -> bool {
            const auto& node = operation::of(plan.order[index]).node();
            const auto& reads = plan.steps[index].reads;
            if (std::holds_alternative<nodes::convert>(node)) {
                return has_an_added_constant(plan, reads[0]);
            }

            const auto* const binary = std::get_if<nodes::binary>(&node);
            const auto constant = std::ranges::find_if(
                reads, [&](std::size_t read) -> bool { return neural::is_constant(plan.order[read]); });
            if (binary == nullptr || constant == reads.end()) {
                return false;
            }

            return *binary != nodes::binary::multiply ||
                   has_an_added_constant(plan, reads[constant == reads.begin() ? 1 : 0]);
        }

        class writer {
          private:
            const backend::plan& m_plan;
            backend::group& m_group;
            std::unordered_map<std::size_t, std::string> m_names{};
            std::size_t m_count{};
            std::uint64_t m_weights{bytes_of_a_line};

            template <typename... ArgumentTypes>
            auto _say(std::format_string<ArgumentTypes...> format, ArgumentTypes&&... arguments) -> void {
                std::format_to(std::back_inserter(m_group.text), format,
                               std::forward<ArgumentTypes>(arguments)...);
            }

            static auto _type_of(const ml::array& array) -> std::string {
                auto four_axes = std::array<std::uint64_t, 4>{1, 1, 1, 1};
                std::ranges::copy_backward(array.shape().extents(), four_axes.end());

                return std::format("tensor<fp16, {}>", four_axes);
            }

            auto _define(std::string_view type, const auto& value) -> std::string {
                auto name = std::format("c{}", m_count++);
                _say("{} {} = const()[name = string(\"{}\"), val = {}({})];\n", type, name, name, type,
                     value);

                return name;
            }

            auto _define_integers(const std::vector<std::uint32_t>& values) -> std::string {
                return _define(std::format("tensor<int32, [{}]>", values.size()), values);
            }

            auto _define_weight(const ml::array& array, std::string_view type) -> std::string {
                auto name = _define(type, std::format("BLOBFILE(path = string(\"@model_path/weights/"
                                                      "weight.bin\"), offset = uint64({}))",
                                                      m_weights));
                m_weights +=
                    bytes_of_a_line + backend::rounded_up(*array.shape().elements() * 2, bytes_of_a_line);
                add_origin(array, m_group.origins);
                m_group.constants.push_back(array);

                return name;
            }

            auto _define_value(std::size_t like, std::string_view value) -> std::string {
                auto name = std::format("v{}", m_count++);
                _say("{} {} = {}[name = string(\"{}\")];\n", _type_of(m_plan.order[like]), name, value, name);

                return name;
            }

            auto _define_step(std::size_t index, std::string_view value) -> void {
                m_names.emplace(index, _define_value(index, value));
            }

            auto _side(std::size_t index) -> std::string {
                if (const auto found = m_names.find(index); found != m_names.end()) {
                    return found->second;
                }

                const auto& operand = m_plan.order[index];
                if (!is_number(operand)) {
                    const auto& weight = unrepeated(operand);
                    return _define_weight(weight, _type_of(weight));
                }
                const auto& source = operation::of(operand);
                const auto number =
                    operation::make(source.node(), {}, operand.dtype(), {1}, source.location());

                return _define_weight(number, _type_of(number));
            }

            auto _write(std::size_t index, const nodes::convolve& node) -> void {
                const auto inputs = operation::of(m_plan.order[index]).inputs();
                const auto weight = _define_weight(inputs[1], _type_of(inputs[1]));
                const auto bias = inputs.size() == 3
                                      ? std::format("bias = {}, ",
                                                    _define_weight(inputs[2], std::format("tensor<fp16, {}>",
                                                                                          inputs[2].shape())))
                                      : std::string{};
                const auto& [stride, padding, dilation, groups, multiply_in] = node.options;
                const auto strides = _define_integers({stride[0], stride[1]});
                const auto pad = _define_integers({padding[0], padding[0], padding[1], padding[1]});
                const auto dilations = _define_integers({dilation[0], dilation[1]});
                const auto parts = _define("int32", groups);
                _define_step(index, std::format("{}({}dilations = {}, groups = {}, pad = {}, "
                                                "pad_type = custom, strides = {}, weight = {}, x = {})",
                                                node.target == nodes::role::first ? "conv_transpose" : "conv",
                                                bias, dilations, parts, pad, strides, weight,
                                                _side(m_plan.steps[index].reads[0])));
            }

            auto _write(std::size_t index, [[maybe_unused]] const nodes::matmul& node) -> void {
                const auto& reads = m_plan.steps[index].reads;
                const auto left = neural::unturned(m_plan, reads[0]);
                const auto right = neural::unturned(m_plan, reads[1]);
                _define_step(index, std::format("matmul(transpose_x = {}, transpose_y = {}, x = {}, y = {})",
                                                left == reads[0] ? "off" : "on",
                                                right == reads[1] ? "off" : "on", _side(left), _side(right)));
            }

            auto _write(std::size_t index, const nodes::binary& node) -> void {
                constexpr auto names = std::array<std::string_view, 3>{"add", "sub", "mul"};
                const auto& reads = m_plan.steps[index].reads;
                const auto left = _side(reads[0]);
                const auto right = _side(reads[1]);
                _define_step(index,
                             std::format("{}(x = {}, y = {})", names[std::to_underlying(node)], left, right));
            }

            auto _write(std::size_t index, const nodes::unary& node) -> void {
                const auto value = _side(m_plan.steps[index].reads[0]);
                if (node.function == nodes::function::relu) {
                    _define_step(index, std::format("relu(x = {})", value));
                    return;
                }

                const auto slope = _define("fp16", as_half(node.parameter));
                if (!has_an_added_constant(m_plan, m_plan.steps[index].reads[0])) {
                    _define_step(index, std::format("leaky_relu(alpha = {}, x = {})", slope, value));
                    return;
                }

                // macOS 27.3 computes a leaky_relu wrong that it joins with a number that was added before.
                const auto rest = _define("fp16", as_half(1 - node.parameter));
                const auto positive = _define_value(index, std::format("relu(x = {})", value));
                const auto lifted = _define_value(index, std::format("mul(x = {}, y = {})", positive, rest));
                const auto sloped = _define_value(index, std::format("mul(x = {}, y = {})", value, slope));
                _define_step(index, std::format("add(x = {}, y = {})", sloped, lifted));
            }

            auto _write(std::size_t index, const nodes::max_pool& node) -> void {
                const auto& [target, window, stride, padding] = node;
                const auto sizes = _define_integers({window[0], window[1]});
                const auto strides = _define_integers({stride[0], stride[1]});
                const auto pad = _define_integers({padding[0], padding[0], padding[1], padding[1]});
                _define_step(index, std::format("max_pool(ceil_mode = off, kernel_sizes = {}, pad = {}, "
                                                "pad_type = custom, strides = {}, x = {})",
                                                sizes, pad, strides, _side(m_plan.steps[index].reads[0])));
            }

            auto _write(std::size_t index, [[maybe_unused]] const nodes::convert& node) -> void {
                m_names.emplace(index, _side(m_plan.steps[index].reads[0]));
            }

          public:
            writer(const backend::plan& plan, backend::group& group) : m_plan(plan), m_group(group) {}

            auto write() -> void {
                _say("func main<ios18>(");
                for (const auto& [place, index] : std::views::zip(std::views::iota(0uz), m_group.inputs)) {
                    const auto& name = m_names.emplace(index, std::format("x{}", place)).first->second;
                    _say("{}{} {}", place == 0 ? "" : ", ", _type_of(m_plan.order[index]), name);
                }
                _say(") {{\n"
                     "string custom = const()[name = string(\"custom\"), val = string(\"custom\")];\n"
                     "bool on = const()[name = string(\"on\"), val = bool(true)];\n"
                     "bool off = const()[name = string(\"off\"), val = bool(false)];\n");
                for (const auto index : m_group.steps) {
                    std::visit(
                        [&]<typename NodeType>(const NodeType& node) -> void {
                            if constexpr (std::same_as<NodeType, nodes::convolve> ||
                                          std::same_as<NodeType, nodes::matmul> ||
                                          std::same_as<NodeType, nodes::binary> ||
                                          std::same_as<NodeType, nodes::unary> ||
                                          std::same_as<NodeType, nodes::max_pool> ||
                                          std::same_as<NodeType, nodes::convert>) {
                                _write(index, node);
                            } else {
                                std::unreachable();
                            }
                        },
                        operation::of(m_plan.order[index]).node());
                }
                _say("}} -> ({});\n", m_names.at(m_group.steps.back()));
            }
        };
    } // namespace

    auto is_weight(const ml::array& array) -> bool {
        const auto* const stored = std::any_cast<backend::storage>(&operation::output_of(array).value);

        return array.evaluated() && (stored == nullptr || !stored->wrapped);
    }

    auto is_constant(const ml::array& operand) -> bool {
        const auto& source = unrepeated(operand);
        auto steps_left = most_steps_of_a_constant;

        return is_number(operand) || (&source != &operand && is_made_of_weights(source, steps_left));
    }

    auto unturned(const backend::plan& plan, std::size_t side) -> std::size_t {
        const auto& array = plan.order[side];
        const auto& step = plan.steps[side];
        const auto* const node = std::get_if<nodes::transpose>(&operation::of(array).node());
        const auto is_read_here_alone = !array.evaluated() && !step.held && step.readers == 1;

        return node != nullptr && is_read_here_alone && backend::turns_matrices(*node) ? step.reads.front()
                                                                                       : side;
    }

    auto write(const backend::plan& plan, backend::group& group) -> void {
        neural::writer{plan, group}.write();
    }

    auto rebuilt(const ml::array& constant) -> ml::array {
        const auto& source = operation::of(constant);
        if (constant.evaluated()) {
            return constant;
        }

        return operation::make(source.node(),
                               source.inputs() | std::views::transform(&neural::rebuilt) |
                                   std::ranges::to<std::vector>(),
                               constant.dtype(), constant.shape(), source.location());
    }

    auto weights_of(std::span<const ml::tensor> constants) -> std::vector<std::byte> {
        struct entry {
            std::uint32_t mark{0xDEADBEEF};
            std::uint32_t of_halves{1};
            std::uint64_t size;
            std::uint64_t begin;
        };
        constexpr auto version = 2U;

        auto file = std::vector<std::byte>{};
        const auto append = [&](std::span<const std::byte> bytes) -> void {
            file.append_range(bytes);
            file.resize(backend::rounded_up(file.size(), bytes_of_a_line));
        };
        const auto head = std::array{static_cast<std::uint32_t>(constants.size()), version};
        append(std::as_bytes(std::span{head}));
        for (const auto& constant : constants) {
            const auto described = entry{
                .size = constant.bytes().size(),
                .begin = file.size() + bytes_of_a_line,
            };
            append(std::as_bytes(std::span{&described, 1}));
            append(constant.bytes());
        }

        return file;
    }
} // namespace rei::ml::backend::neural
