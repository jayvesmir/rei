#include "rei/ml/backend/cpu/device.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "hwy/aligned_allocator.h"

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/convolutions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/loops.hpp"
#include "rei/ml/backend/cpu/pictures.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/reductions.hpp"
#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/sums.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace rei::ml::backend::cpu {
    namespace {
        using ml::detail::operation;

        constexpr auto limits_of_chains = backend::chain_limits{.axes = 4, .inputs = 8, .steps = 16};
        constexpr auto longest_side = std::uint64_t{1} << 23U;
        constexpr auto most_rows = std::uint64_t{1} << 31U;
        constexpr auto most_shares = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

        enum class right_side : std::uint32_t { as_it_lies, copied_straight };

        auto memory_of_the_machine() -> std::uint64_t {
#if defined(_WIN32)
            auto status = MEMORYSTATUSEX{};
            status.dwLength = sizeof(status);
            GlobalMemoryStatusEx(&status);

            return status.ullTotalPhys;
#else
            return static_cast<std::uint64_t>(sysconf(_SC_PHYS_PAGES)) *
                   static_cast<std::uint64_t>(sysconf(_SC_PAGE_SIZE));
#endif
        }

        auto products_for(ml::preference prefer) -> cpu::product_options {
            switch (prefer) {
            case ml::preference::accuracy:
                return {.sums = cpu::sums::in_float64};
            case ml::preference::plain:
                return {.units = {}};
            default:
                return {};
            }
        }

        auto name_with(const cpu::matrix_units& units) -> std::string {
            auto names = std::string{cpu::vector_unit()};
            for (const auto& [is_here, unit] : {
                     std::pair{units.sme2, cpu::unit::sme2},
                     std::pair{units.accelerate, cpu::unit::accelerate},
                     std::pair{units.amx, cpu::unit::amx},
                 }) {
                if (is_here) {
                    names += std::format(", {}", cpu::to_string(unit));
                }
            }

            return std::format("CPU ({})", names);
        }

        auto refused(ml::error_code code, std::string reason) -> backend::chosen {
            return std::unexpected(rei::error{code, std::move(reason)});
        }

        auto path_of(ml::dtype dtype) noexcept -> ml::path {
            return dtype == ml::dtype::float16 || dtype == ml::dtype::bfloat16 ? ml::path::generic
                                                                               : ml::path::hardware;
        }

        auto choose_for_sides(ml::path path, std::uint64_t side) -> backend::chosen {
            if (side > longest_side) {
                return refused(
                    ml::error_code::too_large,
                    std::format("a picture has at most {} pixels an axis, float32 places no half ones beyond",
                                longest_side));
            }

            return backend::choice{.path = path};
        }

        auto bytes_from(const backend::tensor& tensor) -> std::span<std::byte> {
            const auto& [engine, memory, wrapped, offset, strides, path] = tensor.storage;
            return memory.bytes.subspan(offset * ml::bits(tensor.dtype) / 8);
        }

        auto view_of(const backend::tensor& tensor) -> cpu::view {
            return {
                .dtype = tensor.dtype,
                .extents = tensor.extents,
                .strides = tensor.storage.strides,
                .bytes = bytes_from(tensor),
            };
        }

        auto writable_view_of(const backend::tensor& tensor) -> cpu::writable_view {
            return {
                .dtype = tensor.dtype,
                .extents = tensor.extents,
                .strides = tensor.storage.strides,
                .bytes = bytes_from(tensor),
            };
        }

        auto turned(backend::tensor matrix) -> backend::tensor {
            const auto last = matrix.extents.size() - 1;
            std::swap(matrix.extents[last - 1], matrix.extents[last]);
            std::swap(matrix.storage.strides[last - 1], matrix.storage.strides[last]);

            return matrix;
        }

        auto add_products(const backend::work& work, const cpu::product_options& options,
                          cpu::thread_pool& pool) -> void {
            auto sides = std::vector<backend::tensor>{};
            sides.reserve(work.reads.size());
            for (auto i = 0uz; i < work.sum.size(); i++) {
                const auto& left = work.reads[2 * i];
                const auto& right = work.reads[(2 * i) + 1];
                sides.push_back(work.sum[i].is_turned ? turned(right) : left);
                sides.push_back(work.sum[i].is_turned ? turned(left) : right);
            }

            auto pairs = std::vector<cpu::factors>{};
            for (auto i = 0uz; i < sides.size(); i += 2) {
                pairs.push_back({.left = view_of(sides[i]), .right = view_of(sides[i + 1])});
            }
            cpu::multiply(pairs, writable_view_of(work.results.front()), options, pool);
        }

        auto products_in(const ml::array& product) -> std::uint64_t {
            const auto inputs = operation::of(product).inputs();
            const auto left = inputs[0].shape().extents().last<2>();

            return left[0] * left[1] * inputs[1].shape().extents().back();
        }

        auto given_and_read_turned(const ml::array& factor) -> std::optional<std::uint64_t> {
            const auto& source = operation::of(factor);
            const auto* const node = std::get_if<nodes::transpose>(&source.node());
            if (node == nullptr || factor.evaluated() || node->order != std::vector{1U, 0U} ||
                !source.inputs().front().evaluated()) {
                return std::nullopt;
            }

            return operation::id_of(source.inputs().front());
        }

        auto name_of(cpu::unit unit) -> std::string_view {
            return unit == cpu::unit::vectors ? cpu::vector_unit() : cpu::to_string(unit);
        }

        auto node_of(std::uint32_t word) -> cpu::loop_node {
            const auto chosen = (word >> 4U) & 0xFU;
            switch (static_cast<backend::step_kind>(word & 0xFU)) {
            case backend::step_kind::unary:
                return nodes::unary{.function = static_cast<nodes::function>(chosen)};
            case backend::step_kind::binary:
                return static_cast<nodes::binary>(chosen);
            case backend::step_kind::comparison:
                return static_cast<nodes::comparison>(chosen);
            case backend::step_kind::select:
                return nodes::select{};
            }

            std::unreachable();
        }

        auto link_of(std::uint32_t word, std::size_t inputs) -> cpu::link {
            constexpr auto first_link = static_cast<std::uint32_t>(limits_of_chains.inputs);
            auto made = cpu::link{.node = node_of(word)};
            for (auto& read : made.reads) {
                word >>= 8U;
                const auto number = word & 0xFFU;
                read =
                    number < first_link ? number : number - first_link + static_cast<std::uint32_t>(inputs);
            }

            return made;
        }
    } // namespace

    recording::recording(cpu::thread_pool& pool, const cpu::product_options& products, backend::lender lender)
        : m_pool(pool), m_products(products), m_lender(std::move(lender)),
          m_awake(std::make_unique<cpu::spinning>(pool)) {
        m_lender.pass_ended();
    }

    auto recording::ready([[maybe_unused]] std::span<const backend::tensor> operands) const -> void {
        m_lender.pass_ended();
    }

    auto recording::_straight(const backend::tensor& turned) -> cpu::view {
        const auto known =
            std::ranges::find_if(m_straight, [&](const recording::straight_copy& copy) -> bool {
                const auto& storage = copy.turned.storage;
                return storage.memory.handle == turned.storage.memory.handle &&
                       storage.offset == turned.storage.offset && copy.turned.extents == turned.extents &&
                       storage.strides == turned.storage.strides;
            });
        if (known != m_straight.end()) {
            return view_of(known->straight);
        }

        const auto size = cpu::elements(turned.extents) * ml::bits(turned.dtype) / 8;
        auto bytes = hwy::AllocateAligned<std::byte>(size);
        auto straight = backend::tensor{
            .dtype = turned.dtype,
            .extents = turned.extents,
            .storage =
                {
                    .memory = {.size = size, .bytes = {bytes.get(), size}},
                    .strides = backend::dense_strides(turned.extents),
                },
        };
        cpu::copy(view_of(turned), writable_view_of(straight), m_pool);

        return view_of(m_straight.emplace_back(turned, std::move(straight), std::move(bytes)).straight);
    }

    auto recording::compute(const backend::work& work) -> backend::recorded {
        auto& pool = m_pool.get();
        const auto reads = work.reads | std::views::transform(&view_of) | std::ranges::to<std::vector>();
        const auto result = writable_view_of(work.results.front());
        if (!work.chain.empty()) {
            const auto chain = work.chain |
                               std::views::transform([&](const backend::link& link) -> cpu::link {
                                   return link_of(link.word, reads.size());
                               }) |
                               std::ranges::to<std::vector>();
            const auto* const fold = std::get_if<nodes::reduce>(&work.node.get());
            fold == nullptr ? cpu::compute(chain, reads, result, pool)
                            : cpu::compute(*fold, chain, reads, result, pool);

            return {};
        }

        if (!work.sum.empty()) {
            add_products(work, m_products, pool);
            return {};
        }

        std::visit(
            [&]<typename NodeType>(const NodeType& node) -> void {
                if constexpr (std::same_as<NodeType, nodes::matmul>) {
                    const auto is_copied =
                        work.choice.get().variant == std::to_underlying(right_side::copied_straight);
                    const auto pair = cpu::factors{
                        .left = reads[0],
                        .right = is_copied ? _straight(work.reads[1]) : reads[1],
                    };
                    cpu::multiply({&pair, 1}, result, m_products, pool);
                } else if constexpr (std::same_as<NodeType, nodes::convolve>) {
                    cpu::compute(node, reads, result, m_products, pool);
                } else if constexpr (requires { cpu::compute(node, reads, result, pool); }) {
                    cpu::compute(node, reads, result, pool);
                } else {
                    std::unreachable();
                }
            },
            work.node.get());

        return {};
    }

    auto recording::copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded {
        cpu::copy(view_of(source), writable_view_of(result), m_pool.get());
        return {};
    }

    device::device(std::size_t threads, ml::preference prefer)
        : m_pool(std::make_unique<cpu::thread_pool>(threads)), m_products(products_for(prefer)),
          m_limits({
              .bound = memory_of_the_machine() / backend::memory_unit * backend::memory_unit,
              .allocated = memory_of_the_machine() / backend::memory_unit * backend::memory_unit,
              .computes_at_once = true,
          }),
          m_name(name_with(m_products.units)) {}

    auto device::memory_of(const cpu::block& block) noexcept -> backend::memory {
        return {
            .handle = reinterpret_cast<std::uintptr_t>(block.bytes.get()),
            .size = block.size,
            .bytes = {block.bytes.get(), block.size},
        };
    }

    auto device::write(cpu::block& block, std::span<const std::byte> content)
        -> std::expected<void, rei::error> {
        std::ranges::copy(content, block.bytes.get());
        return {};
    }

    auto device::read(const backend::memory& memory, std::uint64_t offset, std::span<std::byte> into)
        -> std::expected<void, rei::error> {
        std::ranges::copy(memory.bytes.subspan(offset, into.size()), into.begin());
        return {};
    }

    auto device::allocate(std::uint64_t size, [[maybe_unused]] backend::use use)
        -> std::expected<cpu::block, rei::error> {
        auto bytes = hwy::AllocateAligned<std::byte>(size);
        if (!bytes) {
            return std::unexpected(rei::error{
                make_error_code(device::out_of_memory),
                std::format("the system gives no {} bytes", size),
            });
        }

        return cpu::block{.bytes = std::move(bytes), .size = size};
    }

    auto device::choose(const ml::array& array) const -> backend::chosen {
        const auto& source = operation::of(array);
        const auto inputs = source.inputs();
        const auto dtype = array.dtype();
        const auto longest_of = [](const ml::array& picture) -> std::uint64_t {
            return std::ranges::max(picture.shape().extents().last<2>());
        };

        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> backend::chosen {
                if constexpr (std::same_as<NodeType, nodes::kernel>) {
                    return refused(ml::error_code::no_kernel, "the CPU engine runs no shaders");
                } else if constexpr (std::same_as<NodeType, nodes::select> ||
                                     std::same_as<NodeType, nodes::concatenate>) {
                    return backend::choice{};
                } else if constexpr (std::same_as<NodeType, nodes::convert>) {
                    return backend::choice{.path = ml::path::generic};
                } else if constexpr (std::same_as<NodeType, nodes::comparison>) {
                    return backend::choice{.path = path_of(inputs[0].dtype())};
                } else if constexpr (std::same_as<NodeType, nodes::random>) {
                    return backend::choice{
                        .path = dtype == ml::dtype::float64 ? ml::path::converted : path_of(dtype),
                    };
                } else if constexpr (std::same_as<NodeType, nodes::matmul>) {
                    const auto given = inputs[0].dtype();
                    return backend::choice{
                        .kernel = name_of(cpu::unit_for(given, products_in(array), 1, m_products)),
                        .path = given == dtype ? ml::path::generic : ml::path::converted,
                    };
                } else if constexpr (std::same_as<NodeType, nodes::convolve>) {
                    const auto is_converted = node.options.multiply_in || inputs[0].dtype() != dtype;
                    return backend::choice{
                        .path = is_converted ? ml::path::converted : ml::path::generic,
                    };
                } else if constexpr (std::same_as<NodeType, nodes::resize>) {
                    return choose_for_sides(path_of(dtype),
                                            std::max(longest_of(inputs[0]), longest_of(array)));
                } else if constexpr (std::same_as<NodeType, nodes::sample>) {
                    switch (node.target) {
                    case nodes::role::result:
                        return choose_for_sides(path_of(inputs[0].dtype()), longest_of(inputs[0]));
                    case nodes::role::first:
                        return choose_for_sides(ml::path::generic, longest_of(array));
                    case nodes::role::second:
                        return choose_for_sides(path_of(inputs[0].dtype()), longest_of(inputs[1]));
                    }

                    std::unreachable();
                } else if constexpr (std::same_as<NodeType, nodes::take>) {
                    const auto is_lookup = node.target == nodes::role::result;
                    if ((is_lookup ? inputs[0] : array).shape().extents().front() > most_rows) {
                        return refused(ml::error_code::too_large,
                                       std::format("a table has at most {} rows, as many as an int32 counts",
                                                   most_rows));
                    }
                    if (is_lookup) {
                        return backend::choice{};
                    }
                    if (cpu::elements(inputs[0].shape().extents()) > most_shares) {
                        return refused(ml::error_code::too_large,
                                       std::format("a kernel counts {} elements at most", most_shares));
                    }

                    return backend::choice{.path = ml::path::generic};
                } else {
                    return backend::choice{.path = path_of(dtype)};
                }
            },
            source.node());
    }

    auto device::join(backend::plan& plan) const -> void {
        backend::join_sums(plan, [](const ml::array& product) -> bool {
            return operation::of(product).inputs().front().dtype() == ml::dtype::float32;
        });
        for (auto& step : plan.steps) {
            if (step.sum) {
                auto products = std::uint64_t{};
                for (const auto& [index, is_turned] : *step.sum) {
                    products += products_in(plan.order[index]);
                }
                step.choice.kernel =
                    name_of(cpu::unit_for(ml::dtype::float32, products, step.sum->size(), m_products));
            }
        }
        _copy_what_products_read_turned(plan);
        backend::join_chains(plan, limits_of_chains);
    }

    auto device::_copy_what_products_read_turned(backend::plan& plan) const -> void {
        auto products = std::unordered_map<std::uint64_t, std::vector<std::size_t>>{};
        for (const auto& [index, step] : std::views::zip(std::views::iota(0uz), plan.steps)) {
            const auto& array = plan.order[index];
            const auto& source = operation::of(array);
            if (step.is_replaced || array.evaluated() ||
                !std::holds_alternative<nodes::matmul>(source.node()) ||
                cpu::unit_for(source.inputs()[0].dtype(), products_in(array), 1, m_products) !=
                    cpu::unit::sme2) {
                continue;
            }
            if (const auto given = given_and_read_turned(source.inputs()[1])) {
                products[*given].push_back(index);
            }
        }

        for (const auto& readers : products | std::views::values) {
            if (readers.size() > 1) {
                for (const auto index : readers) {
                    plan.steps[index].choice.variant = std::to_underlying(right_side::copied_straight);
                }
            }
        }
    }

    auto device::record([[maybe_unused]] std::string_view name, backend::lender lender) const
        -> cpu::recording {
        return {*m_pool, m_products, std::move(lender)};
    }

    auto device::submit([[maybe_unused]] cpu::recording recording,
                        [[maybe_unused]] std::span<const device::ticket> after)
        -> std::expected<device::ticket, rei::error> {
        return device::ticket{};
    }

    auto device::wait([[maybe_unused]] device::ticket ticket) -> std::expected<void, rei::error> {
        return {};
    }

    auto device::done([[maybe_unused]] device::ticket ticket) noexcept -> bool {
        return true;
    }
} // namespace rei::ml::backend::cpu
