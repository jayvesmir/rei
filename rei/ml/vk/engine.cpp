#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/format.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/engine.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk {
    namespace {
        namespace nodes = ml::detail::nodes;
        using ml::detail::operation;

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

            const auto extent = image.extent();
            for (const auto& [dtype, channels, formats] : texels) {
                if (std::ranges::contains(formats, image.format()) && extent.depth == 1 &&
                    image.array_layers() == 1) {
                    return picture{.dtype = dtype, .shape = {extent.height, extent.width, channels}};
                }
            }

            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                "the image needs one layer, and 1 to 4 channels of uint8, uint16, float16 or float32",
            });
        }
    } // namespace

    struct engine::state : backend::engine_state<backend::vk::device> {
        using engine_state::engine_state;

        auto fill(const ml::array& array, const gpu::vk::image& image,
                  std::initializer_list<gpu::vk::ticket> after)
            -> std::expected<backend::storage, rei::error> {
            return _exclusively([&] -> std::expected<backend::storage, rei::error> {
                auto memory =
                    backend::bytes_of(array.dtype(), array.shape().extents(), device().limits().bound)
                        .and_then([&](std::uint64_t bytes) -> std::expected<backend::memory, rei::error> {
                            return _pool().lend_idle(bytes);
                        });
                if (!memory) {
                    return std::unexpected(std::move(memory).error());
                }

                const auto graphics = device().native().queue();
                auto commands = graphics.record("from an image");
                commands.copy(image, backend::vk::buffer_of(*memory));
                const auto ticket = graphics.submit(std::move(commands), after);
                if (!ticket) {
                    return std::unexpected(ticket.error());
                }
                _pool().arrives(*memory, *ticket);

                return backend::storage{
                    .engine = _number(),
                    .memory = std::move(*memory),
                    .strides = backend::dense_strides(array.shape().extents()),
                };
            });
        }

        auto copy_into(const gpu::vk::image& image, const ml::array& texels)
            -> std::expected<gpu::vk::ticket, rei::error> {
            return _exclusively([&] -> std::expected<gpu::vk::ticket, rei::error> {
                const auto graphics = device().native().queue();
                const auto refuse = [&](const rei::error& error) -> rei::error {
                    return ml::detail::error_of(texels, error);
                };
                auto values = operation::hold_host_values();
                if (const auto* const host =
                        std::any_cast<ml::detail::given_tensor>(&operation::output_of(texels).value)) {
                    const auto given = *host;
                    values.unlock();

                    auto commands = graphics.record("to an image");
                    commands.upload(image, given->bytes());
                    return graphics.submit(std::move(commands)).transform_error(refuse);
                }
                values.unlock();

                auto computed = _evaluate({&texels, 1}, {});
                if (!computed) {
                    return computed;
                }

                auto source = backend::tensor_of(texels);
                if (source.storage.wrapped || !backend::contiguous(source) ||
                    source.storage.offset % source.extents.back() != 0) {
                    if (auto caught = _catch_up(); !caught) {
                        return std::unexpected(std::move(caught).error());
                    }

                    auto recording = _record("to an image");
                    auto packed = backend::copied(recording.recorder(), source, source.extents);
                    if (!packed) {
                        return std::unexpected(refuse(packed.error()));
                    }
                    const auto submitted = _submit(std::move(recording), {});
                    if (!submitted) {
                        return std::unexpected(submitted.error());
                    }
                    computed = submitted->ticket;
                    source = std::move(*packed);
                }

                auto commands = graphics.record("to an image");
                commands.copy(backend::vk::buffer_of(source.storage.memory), image,
                              {.buffer_offset = source.storage.offset * ml::bits(source.dtype) / 8});
                auto ticket = graphics.submit(std::move(commands), {*computed}).transform_error(refuse);
                if (ticket) {
                    _pool().hold(source.storage.memory, *ticket);
                }

                return ticket;
            });
        }
    };

    engine::engine(std::shared_ptr<engine::state> state) noexcept : m_state(std::move(state)) {}

    auto engine::features() -> std::vector<gpu::vk::feature> {
        auto wanted = std::vector{
            gpu::vk::feature::vulkan_memory_model_device_scope,
            gpu::vk::feature::shader_buffer_float32_atomic_add_ext,
            gpu::vk::feature::shader_buffer_int64_atomics,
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

    auto engine::device_options() -> gpu::vk::device_options {
        return {.prefer = engine::features(), .compute = true};
    }

    auto engine::make(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<vk::engine, rei::error> {
        return backend::vk::device::make(device, options)
            .transform([&](backend::vk::device made) -> vk::engine {
                return vk::engine{std::make_shared<engine::state>(std::move(made), options)};
            });
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return evaluate(std::span{arrays.begin(), arrays.size()}, after);
    }

    auto engine::evaluate(std::span<const ml::array> arrays,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return m_state->evaluate(arrays, {after.begin(), after.size()});
    }

    auto engine::evaluate(const ml::array& array, std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return evaluate(std::span{&array, 1}, after);
    }

    auto engine::evaluate(const ml::parameters& parameters,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return evaluate(ml::detail::arrays_of(parameters), after);
    }

    auto engine::wait(engine::ticket ticket) const -> std::expected<void, rei::error> {
        return m_state->wait(ticket);
    }

    auto engine::wait(engine::ticket ticket, ml::wait_handler then) const -> void {
        m_state->wait(ticket, std::move(then));
    }

    auto engine::done(engine::ticket ticket) const noexcept -> bool {
        return m_state->done(ticket);
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        return m_state->read(array);
    }

    auto engine::read(const ml::parameters& parameters) const -> std::expected<ml::model, rei::error> {
        return m_state->read(parameters);
    }

    auto engine::read(const ml::array& array, ml::read_handler then) const -> void {
        m_state->read(array, std::move(then));
    }

    auto engine::wrap(std::shared_ptr<const gpu::vk::buffer> buffer, ml::dtype dtype, ml::shape shape,
                      std::uint64_t offset, std::source_location location) const -> ml::array {
        auto made = operation::make(nodes::leaf{}, {}, dtype, std::move(shape), location);
        if (made.error()) {
            return made;
        }

        const auto refuse = [&](std::error_code code, std::string_view reason) -> ml::array {
            return operation::failed(ml::detail::error_of(made, code, reason));
        };
        const auto& device = m_state->device().native();
        if (!buffer) {
            return refuse(ml::error_code::invalid_argument, "there is no buffer to wrap");
        }
        if (buffer->device().handle() != device.handle()) {
            return refuse(ml::error_code::invalid_argument, "the buffer belongs to another device");
        }
        if (!gpu::vk::has(buffer->usage(), gpu::vk::buffer_usage::storage_buffer)) {
            return refuse(ml::error_code::invalid_argument,
                          "the buffer was made without storage_buffer usage");
        }

        auto memory = backend::vk::device::memory_of(*buffer);
        memory.owner = std::move(buffer);
        auto wrapped = m_state->wrap(made, std::move(memory), offset);

        const auto size = made.shape().elements().value_or(0) * ml::bits(dtype) / 8;
        const auto& limits = device.limits();
        if (!wrapped.error() &&
            (offset % limits.minStorageBufferOffsetAlignment) + size > limits.maxStorageBufferRange) {
            return refuse(ml::error_code::too_large,
                          std::format("it takes {} bytes at offset {}, and the device binds {} at most", size,
                                      offset, limits.maxStorageBufferRange));
        }

        return wrapped;
    }

    auto engine::from_image(const gpu::vk::image& image, std::initializer_list<gpu::vk::ticket> after,
                            std::source_location location) const -> ml::array {
        const auto picture = picture_of(image);
        if (!picture) {
            return operation::failed(picture.error(), location);
        }

        auto made = operation::make(nodes::leaf{}, {}, picture->dtype, picture->shape, location);
        if (made.error()) {
            return made;
        }

        auto filled = m_state->fill(made, image, after);
        if (!filled) {
            return operation::failed(ml::detail::error_of(made, filled.error()));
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
            return std::unexpected(ml::detail::error_of(texels, picture.error()));
        }
        if (texels.dtype() != picture->dtype || texels.shape() != picture->shape) {
            return std::unexpected(
                ml::detail::error_of(texels, ml::error_code::invalid_argument,
                                     std::format("the image takes {} {}", picture->dtype, picture->shape)));
        }

        return m_state->copy_into(image, texels);
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        return m_state->path(array);
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return explain(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return m_state->explain(arrays);
    }

    auto engine::unused_tuning() const -> std::vector<std::string> {
        return m_state->device().unused_tuning();
    }

    auto engine::device_name() const -> std::string_view {
        return m_state->device().native().physical().name;
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_state->memory();
    }

    auto engine::trim() const -> void {
        m_state->trim();
    }
} // namespace rei::ml::vk
