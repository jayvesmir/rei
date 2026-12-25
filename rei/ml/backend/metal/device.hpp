#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/commands.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/pipeline.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"

namespace rei::ml::metal {
    struct engine_options;
} // namespace rei::ml::metal

namespace rei::ml::backend::metal {
    using known_pipeline = std::reference_wrapper<const gpu::metal::compute_pipeline>;

    class device;

    class target {
      private:
        metal::device& m_device;
        gpu::metal::commands m_commands;
        backend::lender m_lender;
        std::size_t m_dispatches{};

      public:
        target(metal::device& device, gpu::metal::commands commands, backend::lender lender);
        target(const target&) = delete;
        auto operator=(const target&) -> target& = delete;

        [[nodiscard]] auto commands() noexcept -> gpu::metal::commands& { return m_commands; }
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t { return m_dispatches; }

        [[nodiscard]] auto lend(std::uint64_t bytes) const -> std::expected<backend::lent_memory, rei::error>;
        auto run(const backend::dispatch& dispatch) -> backend::recorded;
        auto wait_for_writes() -> void;
    };

    static_assert(backend::runs_kernels<metal::target>);

    class recording {
      private:
        std::unique_ptr<metal::target> m_target;
        backend::recorder m_recorder;

      public:
        recording(metal::device& device, gpu::metal::commands commands, backend::lender lender);

        [[nodiscard]] auto commands() noexcept -> gpu::metal::commands& { return m_target->commands(); }

        auto ready(std::span<const backend::tensor> operands) -> void;
        auto compute(const backend::work& work) -> backend::recorded;
        auto copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded;
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t { return m_target->dispatches(); }
    };

    class device {
      private:
        gpu::metal::device m_native;
        std::string m_name;
        backend::limits m_limits;
        backend::facts m_facts;
        std::unordered_map<std::string, gpu::metal::compute_pipeline> m_pipelines{};
        std::string m_key{};

        device(const gpu::metal::device& native, const ml::metal::engine_options& options,
               backend::facts facts);

        [[nodiscard]] auto _key_of(const backend::program& program) -> const std::string&;

      public:
        using allocation = std::shared_ptr<const gpu::metal::buffer>;
        using ticket = gpu::metal::ticket;
        using recording = metal::recording;

        static constexpr auto out_of_memory = gpu::metal::error_code::out_of_memory;

        static auto make(const gpu::metal::device& native, const ml::metal::engine_options& options)
            -> std::expected<metal::device, rei::error>;

        [[nodiscard]] auto native() const noexcept -> const gpu::metal::device& { return m_native; }
        [[nodiscard]] auto facts() const noexcept -> const backend::facts& { return m_facts; }

        auto pipeline_of(const backend::program& program) -> std::expected<metal::known_pipeline, rei::error>;

        [[nodiscard]] static auto memory_of(const device::allocation& allocation) noexcept -> backend::memory;
        [[nodiscard]] static auto write(device::allocation& allocation, std::span<const std::byte> content)
            -> std::expected<void, rei::error>;
        [[nodiscard]] static auto read(const backend::memory& memory, std::uint64_t offset,
                                       std::span<std::byte> into) -> std::expected<void, rei::error>;

        [[nodiscard]] auto limits() const noexcept -> backend::limits { return m_limits; }
        [[nodiscard]] auto allocate(std::uint64_t size, backend::use use) const
            -> std::expected<device::allocation, rei::error>;
        [[nodiscard]] auto choose(const ml::array& array) const -> backend::chosen;
        auto join(backend::plan& plan) const -> void;

        [[nodiscard]] auto record(std::string_view name, backend::lender lender) -> metal::recording;
        [[nodiscard]] auto submit(metal::recording recording, std::span<const gpu::metal::ticket> after) const
            -> std::expected<gpu::metal::ticket, rei::error>;
        [[nodiscard]] auto wait(gpu::metal::ticket ticket) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto done(gpu::metal::ticket ticket) const noexcept -> bool;
        auto collect() const noexcept -> void {}
    };

    static_assert(backend::runs_steps<metal::device> && !backend::records_uploads<metal::recording>);

    [[nodiscard]] auto facts_of(const gpu::metal::device& device) -> backend::facts;
    [[nodiscard]] auto buffer_of(const backend::memory& memory) noexcept -> const gpu::metal::buffer&;
} // namespace rei::ml::backend::metal
