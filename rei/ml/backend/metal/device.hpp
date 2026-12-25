#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/commands.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/pipeline.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/neural/unit.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::metal {
    struct engine_options;
} // namespace rei::ml::metal

namespace rei::ml::backend::metal {
    struct buffer_table {
        std::vector<std::optional<std::uint32_t>> arrays;
        std::optional<std::uint32_t> pushed;
    };

    struct pipeline {
        gpu::metal::compute_pipeline native;
        metal::buffer_table buffers;
    };

    using made_pipeline = std::expected<metal::pipeline, rei::error>;
    using pipeline_maker = std::function<auto()->metal::made_pipeline>;
    using awaited_pipeline = std::shared_future<metal::made_pipeline>;

    struct allocation {
        std::shared_ptr<const gpu::metal::buffer> buffer;
        neural::surface surface{};
    };

    class device;

    class target {
      private:
        using step = std::optional<std::reference_wrapper<const ml::array>>;

        struct held_array {
            std::shared_ptr<const gpu::metal::buffer> buffer;
            std::uint64_t offset;
            std::uint64_t size;
        };

        struct held_dispatch {
            target::step step;
            bool waits_for_writes;
            metal::awaited_pipeline pipeline;
            std::vector<target::held_array> arrays;
            std::vector<std::byte> pushed;
            std::array<std::uint32_t, 3> groups;
        };

        struct held_request {
            std::shared_ptr<const neural::program> program;
            std::vector<neural::surface> inputs;
            neural::surface result;
        };

        metal::device& m_device;
        std::string m_name;
        backend::lender m_lender;
        gpu::metal::commands m_commands;
        std::size_t m_dispatches{};
        std::vector<std::variant<target::held_dispatch, target::held_request>> m_held{};
        bool m_holds_a_barrier{false};
        bool m_awaits_a_pipeline{false};
        target::step m_step{};

        [[nodiscard]] auto _has_room_for(const metal::awaited_pipeline& pipeline) const -> bool;
        template <typename ArraysType>
        auto _encode(const metal::pipeline& pipeline, const ArraysType& arrays,
                     std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void;
        auto _hold(const metal::awaited_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                   std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void;
        [[nodiscard]] auto _ends_in_a_request() const noexcept -> bool {
            return !m_held.empty() && std::holds_alternative<target::held_request>(m_held.back());
        }
        auto _submit_what_is_recorded(std::span<const gpu::metal::ticket> after)
            -> std::expected<gpu::metal::ticket, rei::error>;

      public:
        target(metal::device& device, std::string_view name, backend::lender lender);
        target(const target&) = delete;
        auto operator=(const target&) -> target& = delete;

        [[nodiscard]] auto device() const noexcept -> metal::device& { return m_device; }
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t {
            if (m_awaits_a_pipeline) {
                return 0;
            }

            return _ends_in_a_request() ? std::numeric_limits<std::size_t>::max()
                                        : m_dispatches + m_held.size();
        }

        auto begin(target::step step) -> void { m_step = step; }
        [[nodiscard]] auto lend(std::uint64_t bytes) const -> std::expected<backend::lent_memory, rei::error>;
        [[nodiscard]] auto lend_alone(std::uint64_t bytes) const
            -> std::expected<backend::memory, rei::error>;
        auto run(const backend::dispatch& dispatch) -> backend::recorded;
        auto run(const metal::awaited_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                 std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void;
        auto request(std::shared_ptr<const neural::program> program, std::vector<neural::surface> inputs,
                     neural::surface result) -> void;
        auto wait_for_writes() -> void;
        [[nodiscard]] auto submit(std::span<const gpu::metal::ticket> after)
            -> std::expected<gpu::metal::ticket, rei::error>;
    };

    static_assert(backend::runs_kernels<metal::target>);

    class recording {
      private:
        std::unique_ptr<metal::target> m_target;
        backend::recorder m_recorder;

        auto _laid_in_rows(const backend::tensor& read) -> std::expected<backend::tensor, rei::error>;
        auto _request(const backend::work& work) -> backend::recorded;

      public:
        recording(metal::device& device, std::string_view name, backend::lender lender);

        [[nodiscard]] auto target() noexcept -> metal::target& { return *m_target; }
        [[nodiscard]] auto recorder() noexcept -> backend::recorder& { return m_recorder; }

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
        gpu::metal::shader_compiler m_compiler;
        std::unordered_map<std::string, metal::awaited_pipeline> m_pipelines{};
        std::string m_key{};

        std::optional<neural::unit> m_neural{};
        std::unordered_map<std::string, std::shared_ptr<const neural::program>> m_programs{};
        std::unordered_map<std::string, std::uint64_t> m_seen{};
        std::uint64_t m_evaluation{};

        device(const gpu::metal::device& native, const ml::metal::engine_options& options);

      public:
        using allocation = metal::allocation;
        using ticket = gpu::metal::ticket;
        using recording = metal::recording;

        static constexpr auto out_of_memory = gpu::metal::error_code::out_of_memory;

        static auto make(const gpu::metal::device& native, const ml::metal::engine_options& options)
            -> std::expected<metal::device, rei::error>;

        [[nodiscard]] auto native() const noexcept -> const gpu::metal::device& { return m_native; }
        [[nodiscard]] auto facts() const noexcept -> const backend::facts& { return m_facts; }
        [[nodiscard]] auto compiler() const noexcept -> const gpu::metal::shader_compiler& {
            return m_compiler;
        }

        auto pipeline(const std::string& key, metal::pipeline_maker make) -> const metal::awaited_pipeline&;
        auto pipeline_of(const backend::dispatch& dispatch) -> const metal::awaited_pipeline&;

        [[nodiscard]] auto neural() const noexcept -> const neural::unit& { return *m_neural; }
        auto leave_neural_engine() -> rei::error;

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
        auto make_programs(const backend::plan& plan, const backend::constant_reader& read) -> bool;

        [[nodiscard]] auto record(std::string_view name, backend::lender lender) -> metal::recording;
        [[nodiscard]] auto submit(metal::recording recording, std::span<const gpu::metal::ticket> after)
            -> std::expected<gpu::metal::ticket, rei::error>;
        [[nodiscard]] auto wait(gpu::metal::ticket ticket) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto done(gpu::metal::ticket ticket) const noexcept -> bool;
        auto collect() const noexcept -> void {}
    };

    static_assert(backend::runs_steps<metal::device> && backend::makes_programs<metal::device> &&
                  !backend::records_uploads<metal::recording>);

    [[nodiscard]] auto facts_of(const gpu::metal::device& device) -> backend::facts;
    [[nodiscard]] auto allocation_of(const backend::memory& memory) noexcept -> const device::allocation&;

    auto record(metal::recording& recording, const nodes::kernel& node,
                std::span<const backend::tensor> inputs, std::span<const backend::tensor> results)
        -> backend::recorded;
} // namespace rei::ml::backend::metal
