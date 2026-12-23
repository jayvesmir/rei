#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/format.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk {
    namespace {
        namespace nodes = ml::detail::nodes;
        using ml::detail::operation;

        constexpr auto most_running = 2uz;

        constinit auto next_engine = std::atomic<std::uint64_t>{1};

        struct step {
            std::size_t readers{};
            bool kept{};
            detail::choice choice{};
            std::optional<detail::storage> storage{};
        };

        using plan = std::unordered_map<std::uint64_t, step>;

        struct readback {
            detail::shared_buffer buffer;
            gpu::vk::ticket ticket;
        };

        template <typename NodeType>
        concept value_node = std::same_as<NodeType, nodes::leaf> || std::same_as<NodeType, nodes::full>;

        template <typename NodeType>
        concept view_node =
            std::same_as<NodeType, nodes::broadcast> || std::same_as<NodeType, nodes::reshape> ||
            std::same_as<NodeType, nodes::transpose> || std::same_as<NodeType, nodes::slice> ||
            std::same_as<NodeType, nodes::detach>;

        struct texel {
            ml::dtype dtype;
            std::uint64_t channels;
            std::array<gpu::vk::format, 3> formats;
        };

        struct picture {
            ml::dtype dtype;
            ml::shape shape;
        };

        auto picture_of(const gpu::vk::image& image) -> std::expected<picture, rei::error> {
            using enum gpu::vk::format;
            using enum ml::dtype;
            static constexpr auto texels = std::to_array<texel>({
                {.dtype = uint8, .channels = 1, .formats = {r8_unorm, r8_uint, r8_srgb}},
                {.dtype = uint8, .channels = 2, .formats = {r8g8_unorm, r8g8_uint, r8g8_srgb}},
                {.dtype = uint8, .channels = 3, .formats = {r8g8b8_unorm, r8g8b8_uint, r8g8b8_srgb}},
                {.dtype = uint8, .channels = 3, .formats = {b8g8r8_unorm, b8g8r8_uint, b8g8r8_srgb}},
                {.dtype = uint8, .channels = 4, .formats = {r8g8b8a8_unorm, r8g8b8a8_uint, r8g8b8a8_srgb}},
                {.dtype = uint8, .channels = 4, .formats = {b8g8r8a8_unorm, b8g8r8a8_uint, b8g8r8a8_srgb}},
                {.dtype = uint16, .channels = 1, .formats = {r16_unorm, r16_uint}},
                {.dtype = uint16, .channels = 2, .formats = {r16g16_unorm, r16g16_uint}},
                {.dtype = uint16, .channels = 3, .formats = {r16g16b16_unorm, r16g16b16_uint}},
                {.dtype = uint16, .channels = 4, .formats = {r16g16b16a16_unorm, r16g16b16a16_uint}},
                {.dtype = float16, .channels = 1, .formats = {r16_sfloat}},
                {.dtype = float16, .channels = 2, .formats = {r16g16_sfloat}},
                {.dtype = float16, .channels = 3, .formats = {r16g16b16_sfloat}},
                {.dtype = float16, .channels = 4, .formats = {r16g16b16a16_sfloat}},
                {.dtype = float32, .channels = 1, .formats = {r32_sfloat}},
                {.dtype = float32, .channels = 2, .formats = {r32g32_sfloat}},
                {.dtype = float32, .channels = 3, .formats = {r32g32b32_sfloat}},
                {.dtype = float32, .channels = 4, .formats = {r32g32b32a32_sfloat}},
            });

            const auto found = std::ranges::find_if(texels, [&](const texel& each) -> bool {
                return std::ranges::contains(each.formats, image.format());
            });
            const auto extent = image.extent();
            if (found == texels.end() || extent.depth != 1 || image.array_layers() != 1) {
                return std::unexpected(rei::error{
                    ml::error_code::invalid_argument,
                    "the image needs one layer, and 1 to 4 channels of uint8, uint16, float16 or float32",
                });
            }

            return picture{.dtype = found->dtype, .shape = {extent.height, extent.width, found->channels}};
        }

        auto extents_of(const ml::array& array) -> std::vector<std::uint64_t> {
            return std::ranges::to<std::vector>(array.shape().extents());
        }

        auto tensor_of(const ml::array& array) -> detail::tensor {
            return {
                .dtype = array.dtype(),
                .extents = extents_of(array),
                .storage = std::any_cast<const detail::storage&>(operation::output_of(array).value),
            };
        }

        auto contiguous(const detail::tensor& tensor) -> bool {
            const auto layout = detail::merged({&tensor, 1});
            return layout.extents.size() == 1 &&
                   (layout.strides.front().front() == 1 || layout.extents.front() == 1);
        }

        auto reshaped(const detail::tensor& source, std::span<const std::uint64_t> extents)
            -> std::optional<std::vector<std::uint64_t>> {
            const auto layout = detail::merged({&source, 1});
            auto strides = std::vector<std::uint64_t>(extents.size());
            auto block = layout.extents.size();
            auto stride = std::uint64_t{};
            auto left = std::uint64_t{1};

            for (auto axis = extents.size(); axis > 0; axis--) {
                const auto extent = extents[axis - 1];
                if (extent == 1) {
                    continue;
                }
                if (left == 1) {
                    block--;
                    stride = layout.strides.front()[block];
                    left = layout.extents[block];
                }
                if (left % extent != 0) {
                    return std::nullopt;
                }

                strides[axis - 1] = stride;
                stride *= extent;
                left /= extent;
            }

            return strides;
        }

        template <view_node NodeType>
        auto viewed(const NodeType& node, const detail::tensor& source,
                    std::span<const std::uint64_t> extents) -> std::optional<std::vector<std::uint64_t>> {
            if constexpr (std::same_as<NodeType, nodes::transpose>) {
                return node.order | std::views::transform([&](std::uint32_t axis) -> std::uint64_t {
                           return source.storage.strides[axis];
                       }) |
                       std::ranges::to<std::vector>();
            } else if constexpr (std::same_as<NodeType, nodes::broadcast>) {
                auto strides = std::vector<std::uint64_t>(extents.size());
                const auto added = extents.size() - source.extents.size();
                for (auto axis = 0uz; axis < source.extents.size(); axis++) {
                    if (source.extents[axis] == extents[added + axis]) {
                        strides[added + axis] = source.storage.strides[axis];
                    }
                }

                return strides;
            } else if constexpr (std::same_as<NodeType, nodes::slice>) {
                return source.storage.strides;
            } else {
                return reshaped(source, extents);
            }
        }

        template <typename NodeType>
        auto place(detail::recorder& recorder, const NodeType& node, const detail::choice& choice,
                   std::span<const detail::tensor> inputs, const ml::array& array)
            -> std::expected<detail::storage, rei::error> {
            const auto extents = extents_of(array);

            if constexpr (value_node<NodeType>) {
                return std::unexpected(rei::error{ml::error_code::invalid_argument, "it has no value"});
            } else if constexpr (view_node<NodeType>) {
                const auto& source = inputs.front();
                if (auto strides = viewed(node, source, extents)) {
                    auto view = source.storage;
                    view.strides = std::move(*strides);
                    if constexpr (std::same_as<NodeType, nodes::slice>) {
                        view.offset += node.begin * view.strides[node.axis];
                    }

                    return view;
                }

                recorder.ready(inputs);
                auto result = recorder.scratch(array.dtype(), source.extents);
                if (!result) {
                    return std::unexpected(std::move(result).error());
                }
                if (auto copied = detail::copy(recorder, source, *result); !copied) {
                    return std::unexpected(std::move(copied).error());
                }
                result->storage.strides = *array.shape().strides();

                return std::move(result->storage);
            } else {
                recorder.ready(inputs);
                auto result = recorder.scratch(array.dtype(), extents);
                if (!result) {
                    return std::unexpected(std::move(result).error());
                }
                if (auto recorded = detail::record(recorder, node, choice, inputs, *result); !recorded) {
                    return std::unexpected(std::move(recorded).error());
                }

                return std::move(result->storage);
            }
        }

        auto upload_tensors(detail::recorder& recorder, std::span<const ml::array> order, plan& steps)
            -> detail::recorded {
            for (const auto& array : order) {
                auto& step = steps[operation::id_of(array)];
                const auto* const tensor = std::any_cast<ml::tensor>(&operation::output_of(array).value);
                if (tensor == nullptr || step.readers == 0) {
                    continue;
                }

                auto target = recorder.scratch(array.dtype(), extents_of(array));
                if (!target) {
                    return std::unexpected(
                        ml::detail::error_of(array, target.error().code(), target.error().detail()));
                }

                recorder.commands().upload(*target->storage.buffer, tensor->bytes());
                step.storage = std::move(target->storage);
            }

            return {};
        }

        auto compute(detail::recorder& recorder, std::span<const ml::array> order, plan& steps)
            -> detail::recorded {
            for (const auto& array : order) {
                auto& step = steps[operation::id_of(array)];
                if (step.storage || array.evaluated()) {
                    continue;
                }

                const auto& source = operation::of(array);
                const auto inputs = source.inputs() |
                                    std::views::transform([&](const ml::array& input) -> detail::tensor {
                                        return {
                                            .dtype = input.dtype(),
                                            .extents = extents_of(input),
                                            .storage = *steps[operation::id_of(input)].storage,
                                        };
                                    }) |
                                    std::ranges::to<std::vector>();

                auto placed = std::visit(
                    [&](const auto& node) -> std::expected<detail::storage, rei::error> {
                        return place(recorder, node, step.choice, inputs, array);
                    },
                    source.node());
                if (!placed) {
                    return std::unexpected(
                        ml::detail::error_of(array, placed.error().code(), placed.error().detail()));
                }
                placed->path = step.choice.path;
                step.storage = std::move(*placed);

                for (const auto& input : source.inputs()) {
                    auto& read = steps[operation::id_of(input)];
                    read.readers--;
                    if (read.readers == 0 && !read.kept) {
                        read.storage.reset();
                    }
                }
            }

            return {};
        }
    } // namespace

    struct engine::state {
        detail::resources resources;
        std::mutex mutex{};
        std::vector<gpu::vk::ticket> running{};
        gpu::vk::ticket last{};
        gpu::vk::ticket awaited{};

        [[nodiscard]] auto choose(const ml::array& array) const -> detail::chosen {
            const auto& value = operation::output_of(array).value;
            if (value.has_value()) {
                const auto* const stored = std::any_cast<detail::storage>(&value);
                const auto ours = stored != nullptr && stored->engine == resources.engine;
                if (!ours && value.type() != typeid(ml::tensor)) {
                    return std::unexpected(ml::detail::error_of(array, ml::error_code::invalid_argument,
                                                                "another engine holds its value"));
                }

                return detail::choice{};
            }

            return std::visit(
                       [&]<typename NodeType>(const NodeType& node) -> detail::chosen {
                           if constexpr (value_node<NodeType> || view_node<NodeType>) {
                               return detail::choice{};
                           } else {
                               return detail::choose(resources.facts, node, array);
                           }
                       },
                       operation::of(array).node())
                .transform_error([&](const rei::error& error) -> rei::error {
                    return ml::detail::error_of(array, error.code(), error.detail());
                });
        }

        auto catch_up() -> std::expected<void, rei::error> {
            while (running.size() >= most_running) {
                if (auto waited = resources.device.wait(running.front()); !waited) {
                    return waited;
                }

                resources.pool->finished(running.front());
                running.erase(running.begin());
            }

            return {};
        }

        auto submit(detail::recorder& recorder, std::span<const gpu::vk::ticket> after)
            -> std::expected<gpu::vk::ticket, rei::error> {
            auto ticket = resources.queue.submit(std::move(recorder.commands()), after);
            if (ticket) {
                resources.pool->submitted(*ticket);
                running.push_back(*ticket);
                last = *ticket;
            }

            return ticket;
        }

        template <typename CallType> auto with_room(const CallType& call) -> std::invoke_result_t<CallType> {
            auto result = call();
            if (result || result.error().code() != gpu::vk::error_code::out_of_memory) {
                return result;
            }

            resources.pool->trim();
            if (auto waited = resources.device.wait(last); !waited) {
                return std::unexpected(std::move(waited).error());
            }

            return call();
        }

        auto place_constants(std::span<const ml::array> order, plan& steps)
            -> std::expected<detail::shared_buffer, rei::error> {
            auto missing = order | std::views::filter([](const ml::array& array) -> bool {
                               return !array.evaluated() &&
                                      std::holds_alternative<nodes::full>(operation::of(array).node());
                           });
            const auto bits = missing | std::views::transform([](const ml::array& array) -> std::uint64_t {
                                  return std::get<nodes::full>(operation::of(array).node()).bits;
                              }) |
                              std::ranges::to<std::vector>();
            if (bits.empty()) {
                return detail::shared_buffer{};
            }

            auto constants = resources.pool->lend(std::as_bytes(std::span{bits}));
            if (!constants) {
                return constants;
            }

            auto slot = std::uint64_t{};
            for (const auto& array : missing) {
                steps[operation::id_of(array)].storage = detail::storage{
                    .engine = resources.engine,
                    .buffer = *constants,
                    .offset = slot * 64 / ml::bits(array.dtype()),
                    .strides = std::vector<std::uint64_t>(array.shape().extents().size()),
                };
                slot++;
            }

            return constants;
        }

        auto evaluate(std::span<const ml::array> arrays, std::initializer_list<gpu::vk::ticket> after)
            -> std::expected<gpu::vk::ticket, rei::error> {
            for (const auto& array : arrays) {
                if (const auto& error = array.error()) {
                    return std::unexpected(*error);
                }
            }

            const auto order = ml::detail::reachable(arrays);
            auto steps = plan{};
            auto filled = awaited;
            for (const auto& array : order) {
                auto chosen = choose(array);
                if (!chosen) {
                    return std::unexpected(std::move(chosen).error());
                }

                auto& step = steps[operation::id_of(array)];
                step.choice = std::move(*chosen);
                if (const auto* const stored =
                        std::any_cast<detail::storage>(&operation::output_of(array).value)) {
                    step.storage = *stored;
                    if (stored->filled_by && stored->filled_by->value > filled.value) {
                        filled = *stored->filled_by;
                    }
                }
                for (const auto& input : operation::of(array).inputs()) {
                    steps[operation::id_of(input)].readers++;
                }
            }
            for (const auto& array : order) {
                auto& step = steps[operation::id_of(array)];
                step.kept = operation::references_to(array) > step.readers + 1;
            }

            auto waits = std::ranges::to<std::vector>(after);
            if (filled.value > awaited.value) {
                waits.push_back(filled);
            }
            if (waits.empty() && std::ranges::all_of(order, &ml::array::evaluated)) {
                return last;
            }
            if (auto caught = catch_up(); !caught) {
                return std::unexpected(std::move(caught).error());
            }
            resources.pool->next_evaluation();

            auto recorder = detail::recorder{resources, "evaluate"};
            const auto constants = place_constants(order, steps);
            if (!constants) {
                return std::unexpected(constants.error());
            }
            if (auto uploaded = upload_tensors(recorder, order, steps); !uploaded) {
                return std::unexpected(std::move(uploaded).error());
            }
            if (auto computed = compute(recorder, order, steps); !computed) {
                return std::unexpected(std::move(computed).error());
            }

            auto ticket = submit(recorder, waits);
            if (!ticket) {
                return ticket;
            }
            awaited = filled;

            for (const auto& array : order) {
                auto& step = steps[operation::id_of(array)];
                const auto& value = operation::output_of(array).value;
                if (step.kept && step.storage && value.type() != typeid(detail::storage)) {
                    operation::of(array).settle({std::any{std::move(*step.storage)}});
                }
            }

            return ticket;
        }

        auto copy_out(const ml::array& array) -> std::expected<readback, rei::error> {
            if (auto evaluated = evaluate({&array, 1}, {}); !evaluated) {
                return std::unexpected(std::move(evaluated).error());
            }
            if (auto caught = catch_up(); !caught) {
                return std::unexpected(std::move(caught).error());
            }

            const auto source = tensor_of(array);
            const auto width = std::uint64_t{ml::bits(source.dtype)} / 8;
            const auto size = detail::elements(source.extents) * width;
            const auto transferred = contiguous(source) && !source.storage.wrapped;
            if (const auto bound = resources.pool->size_of(source.dtype, array.shape());
                !transferred && !bound) {
                return std::unexpected(
                    ml::detail::error_of(array, bound.error().code(), bound.error().detail()));
            }

            auto buffer =
                gpu::vk::buffer::make(resources.device, {
                                                            .size = size,
                                                            .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                     gpu::vk::buffer_usage::transfer_dst,
                                                            .host = gpu::vk::host_access::read_write,
                                                            .name = "readback",
                                                        });
            if (!buffer) {
                return std::unexpected(std::move(buffer).error());
            }
            const auto target = std::make_shared<const gpu::vk::buffer>(std::move(*buffer));

            auto recorder = detail::recorder{resources, "read"};
            if (transferred) {
                recorder.commands().copy(*source.storage.buffer, *target,
                                         {.source_offset = source.storage.offset * width, .size = size});
            } else {
                auto copied = detail::copy(recorder, source,
                                           {
                                               .dtype = source.dtype,
                                               .extents = source.extents,
                                               .storage =
                                                   {
                                                       .buffer = target,
                                                       .strides = *array.shape().strides(),
                                                   },
                                           });
                if (!copied) {
                    return std::unexpected(
                        ml::detail::error_of(array, copied.error().code(), copied.error().detail()));
                }
            }

            return submit(recorder, {}).transform([&](gpu::vk::ticket ticket) -> readback {
                return {.buffer = target, .ticket = ticket};
            });
        }

        auto fill(const ml::array& array, const gpu::vk::image& image,
                  std::initializer_list<gpu::vk::ticket> after)
            -> std::expected<detail::storage, rei::error> {
            auto buffer =
                resources.pool->size_of(array.dtype(), array.shape())
                    .and_then([&](std::uint64_t size) -> std::expected<detail::shared_buffer, rei::error> {
                        return resources.pool->lend(size);
                    });
            if (!buffer) {
                return std::unexpected(std::move(buffer).error());
            }

            const auto graphics = resources.device.queue();
            auto commands = graphics.record("from an image");
            commands.copy(image, **buffer);
            auto waits = std::ranges::to<std::vector>(after);
            waits.push_back(last);
            const auto ticket = graphics.submit(std::move(commands), waits);
            if (!ticket) {
                return std::unexpected(ticket.error());
            }
            resources.pool->hold(**buffer, *ticket);

            return detail::storage{
                .engine = resources.engine,
                .buffer = std::move(*buffer),
                .strides = *array.shape().strides(),
                .filled_by = *ticket,
            };
        }

        auto copy_into(const gpu::vk::image& image, const ml::array& texels)
            -> std::expected<gpu::vk::ticket, rei::error> {
            const auto graphics = resources.device.queue();
            const auto refused = [&](const rei::error& error) -> rei::error {
                return ml::detail::error_of(texels, error.code(), error.detail());
            };
            if (const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(texels).value)) {
                auto commands = graphics.record("to an image");
                commands.upload(image, host->bytes());
                return graphics.submit(std::move(commands)).transform_error(refused);
            }

            auto computed = evaluate({&texels, 1}, {});
            if (!computed) {
                return computed;
            }

            auto source = tensor_of(texels);
            if (source.storage.wrapped || !contiguous(source) ||
                source.storage.offset % source.extents.back() != 0) {
                if (auto caught = catch_up(); !caught) {
                    return std::unexpected(std::move(caught).error());
                }

                auto recorder = detail::recorder{resources, "to an image"};
                auto packed = recorder.scratch(source.dtype, source.extents);
                if (!packed) {
                    return std::unexpected(refused(packed.error()));
                }
                if (const auto copied = detail::copy(recorder, source, *packed); !copied) {
                    return std::unexpected(refused(copied.error()));
                }
                computed = submit(recorder, {});
                if (!computed) {
                    return computed;
                }
                source = std::move(*packed);
            }

            auto commands = graphics.record("to an image");
            commands.copy(*source.storage.buffer, image,
                          {.buffer_offset = source.storage.offset * ml::bits(source.dtype) / 8});
            auto ticket = graphics.submit(std::move(commands), {*computed}).transform_error(refused);
            if (ticket) {
                resources.pool->hold(*source.storage.buffer, *ticket);
            }

            return ticket;
        }
    };

    engine::engine(std::shared_ptr<engine::state> state) noexcept : m_state(std::move(state)) {}

    auto engine::features() -> std::vector<gpu::vk::feature> {
        auto wanted = std::vector{
            gpu::vk::feature::vulkan_memory_model_device_scope,
            gpu::vk::feature::shader_buffer_float32_atomic_add_ext,
        };
        for (auto i = 0U; i <= std::to_underlying(ml::dtype::uint64); i++) {
            const auto dtype = static_cast<ml::dtype>(i);
            for (const auto& needed : {
                     vk::features(dtype, vk::level::storage),
                     vk::features(dtype, vk::level::arithmetic),
                     vk::matrix_features(dtype),
                 }) {
                for (const auto feature : needed.value_or(std::span<const gpu::vk::feature>{})) {
                    if (!std::ranges::contains(wanted, feature)) {
                        wanted.push_back(feature);
                    }
                }
            }
        }

        return wanted;
    }

    auto engine::make(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<vk::engine, rei::error> {
        auto matrices = device.cooperative_matrices();
        if (!matrices) {
            return std::unexpected(std::move(matrices).error());
        }

        auto enabled = engine::features();
        std::erase_if(enabled, [&](gpu::vk::feature feature) -> bool { return !device.has(feature); });

        return vk::engine{std::make_shared<engine::state>(detail::resources{
            .device = device,
            .queue = device.compute_queue().value_or(device.queue()),
            .facts =
                {
                    .features = std::move(enabled),
                    .matrices = std::move(*matrices),
                    .subgroups = device.subgroups(),
                    .largest_buffer = detail::buffer_limit(device),
                    .narrow_float64 = options.narrow_float64,
                },
            .engine = next_engine.fetch_add(1, std::memory_order_relaxed),
            .pool = std::make_shared<detail::pool>(device, options.name),
        })};
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return evaluate(std::span{arrays.begin(), arrays.size()}, after);
    }

    auto engine::evaluate(std::span<const ml::array> arrays,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        const auto lock = std::scoped_lock{m_state->mutex};

        return m_state->with_room(
            [&] -> std::expected<gpu::vk::ticket, rei::error> { return m_state->evaluate(arrays, after); });
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        auto& self = *m_state;

        auto lock = std::unique_lock{self.mutex};
        if (const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(array).value)) {
            return *host;
        }
        const auto copied =
            self.with_room([&] -> std::expected<readback, rei::error> { return self.copy_out(array); });
        lock.unlock();

        if (!copied) {
            return std::unexpected(copied.error());
        }
        if (auto waited = self.resources.device.wait(copied->ticket); !waited) {
            return std::unexpected(std::move(waited).error());
        }
        self.resources.pool->finished(copied->ticket);

        auto made = ml::tensor::make(array.dtype(), array.shape());
        if (made) {
            if (auto read = copied->buffer->read(made->bytes()); !read) {
                return std::unexpected(std::move(read).error());
            }
        }

        return made;
    }

    auto engine::wrap(std::shared_ptr<const gpu::vk::buffer> buffer, ml::dtype dtype, ml::shape shape,
                      std::uint64_t offset, std::source_location location) const -> ml::array {
        auto made = operation::make(nodes::leaf{}, {}, dtype, std::move(shape), location);
        if (made.error()) {
            return made;
        }

        const auto refused = [&](std::error_code code, std::string_view reason) -> ml::array {
            return operation::failed(ml::detail::error_of(made, code, reason));
        };
        const auto width = std::uint64_t{ml::bits(dtype)} / 8;
        const auto size = m_state->resources.pool->size_of(dtype, made.shape());

        if (!buffer) {
            return refused(ml::error_code::invalid_argument, "there is no buffer to wrap");
        }
        if (buffer->device().handle() != m_state->resources.device.handle()) {
            return refused(ml::error_code::invalid_argument, "the buffer belongs to another device");
        }
        if (!gpu::vk::has(buffer->usage(), gpu::vk::buffer_usage::storage_buffer)) {
            return refused(ml::error_code::invalid_argument,
                           "the buffer was made without storage_buffer usage");
        }
        if (!size) {
            return refused(size.error().code(), size.error().detail());
        }
        if (offset % width != 0) {
            return refused(ml::error_code::invalid_argument,
                           std::format("the offset {} is no multiple of {} bytes", offset, width));
        }
        if (offset > buffer->size() || *size > buffer->size() - offset) {
            return refused(ml::error_code::invalid_argument,
                           std::format("{} bytes at offset {} go past the end of the buffer at {}", *size,
                                       offset, buffer->size()));
        }
        if (const auto& limits = m_state->resources.device.limits();
            (offset % limits.minStorageBufferOffsetAlignment) + *size > limits.maxStorageBufferRange) {
            return refused(ml::error_code::too_large,
                           std::format("{} bytes at offset {} are more than the {} that the device binds",
                                       *size, offset, limits.maxStorageBufferRange));
        }

        operation::output_of(made).value = detail::storage{
            .engine = m_state->resources.engine,
            .buffer = std::move(buffer),
            .wrapped = true,
            .offset = offset / width,
            .strides = *made.shape().strides(),
        };

        return made;
    }

    auto engine::from_image(const gpu::vk::image& image, std::initializer_list<gpu::vk::ticket> after,
                            std::source_location location) const -> ml::array {
        const auto picture = picture_of(image);
        if (!picture) {
            return operation::failed(rei::error{picture.error().code(), picture.error().detail(), location});
        }

        auto made = operation::make(nodes::leaf{}, {}, picture->dtype, picture->shape, location);
        if (made.error()) {
            return made;
        }

        const auto lock = std::scoped_lock{m_state->mutex};
        auto filled = m_state->with_room(
            [&] -> std::expected<detail::storage, rei::error> { return m_state->fill(made, image, after); });
        if (!filled) {
            return operation::failed(
                ml::detail::error_of(made, filled.error().code(), filled.error().detail()));
        }
        operation::output_of(made).value = std::move(*filled);

        return made;
    }

    auto engine::to_image(const ml::array& texels, const gpu::vk::image& image) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        if (const auto& error = texels.error()) {
            return std::unexpected(*error);
        }

        const auto picture = picture_of(image);
        if (!picture) {
            return std::unexpected(
                ml::detail::error_of(texels, picture.error().code(), picture.error().detail()));
        }
        if (texels.dtype() != picture->dtype || texels.shape() != picture->shape) {
            return std::unexpected(
                ml::detail::error_of(texels, ml::error_code::invalid_argument,
                                     std::format("the image takes {} {}", picture->dtype, picture->shape)));
        }

        const auto lock = std::scoped_lock{m_state->mutex};

        return m_state->with_room(
            [&] -> std::expected<gpu::vk::ticket, rei::error> { return m_state->copy_into(image, texels); });
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        if (array.error()) {
            return std::nullopt;
        }

        const auto lock = std::scoped_lock{m_state->mutex};
        const auto& value = operation::output_of(array).value;
        if (const auto* const stored = std::any_cast<detail::storage>(&value)) {
            return stored->path;
        }

        return m_state->choose(array).value_or(detail::choice{}).path;
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return explain(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        for (const auto& array : arrays) {
            if (const auto& error = array.error()) {
                return std::unexpected(*error);
            }
        }

        const auto lock = std::scoped_lock{m_state->mutex};
        auto steps = std::vector<ml::engine_step>{};
        for (const auto& array : ml::detail::reachable(arrays)) {
            const auto chosen = m_state->choose(array);
            if (!chosen) {
                return std::unexpected(chosen.error());
            }

            const auto& source = operation::of(array);
            const auto computed = std::visit(
                []<typename NodeType>(const NodeType&) -> bool {
                    return !value_node<NodeType> && !view_node<NodeType>;
                },
                source.node());
            if (computed && !array.evaluated()) {
                steps.push_back({
                    .operation = ml::detail::name_of(source.node()),
                    .dtype = array.dtype(),
                    .shape = array.shape(),
                    .path = chosen->path,
                    .location = source.location(),
                });
            }
        }

        return steps;
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_state->resources.pool->memory();
    }

    auto engine::trim() const -> void {
        m_state->resources.pool->trim();
    }
} // namespace rei::ml::vk
