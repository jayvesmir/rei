#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::vk {
    struct engine_options;
} // namespace rei::ml::vk

namespace rei::ml::backend::vk {
    using known_pipeline = std::reference_wrapper<const gpu::vk::compute_pipeline>;

    class device;

    class target {
      private:
        struct open_pass {
            gpu::vk::compute_pass pass;

            explicit open_pass(gpu::vk::commands& commands)
                : pass(commands.compute({.concurrent = true, .name = "kernels"})) {}
        };

        vk::device& m_device;
        gpu::vk::commands m_commands;
        backend::lender m_lender;
        std::optional<target::open_pass> m_open{};
        std::size_t m_dispatches{};
        std::vector<gpu::vk::descriptor> m_descriptors{};

      public:
        target(vk::device& device, gpu::vk::commands commands, backend::lender lender);
        target(const target&) = delete;
        auto operator=(const target&) -> target& = delete;

        [[nodiscard]] auto device() const noexcept -> vk::device& { return m_device; }
        [[nodiscard]] auto commands() noexcept -> gpu::vk::commands& { return m_commands; }
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t { return m_dispatches; }

        [[nodiscard]] auto lend(std::uint64_t bytes) const -> std::expected<backend::lent_memory, rei::error>;
        auto run(const backend::dispatch& dispatch) -> backend::recorded;
        auto run(const gpu::vk::compute_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                 std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void;
        auto wait_for_writes() -> void;
    };

    static_assert(backend::runs_kernels<vk::target>);

    class recording {
      private:
        std::unique_ptr<vk::target> m_target;
        backend::recorder m_recorder;

      public:
        recording(vk::device& device, gpu::vk::commands commands, backend::lender lender);

        [[nodiscard]] auto target() noexcept -> vk::target& { return *m_target; }
        [[nodiscard]] auto recorder() noexcept -> backend::recorder& { return m_recorder; }
        auto commands() -> gpu::vk::commands&;

        auto upload(const backend::memory& memory, std::span<const std::byte> content) -> void;
        auto ready(std::span<const backend::tensor> operands) -> void;
        auto compute(const backend::work& work) -> backend::recorded;
        auto copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded;
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t { return m_target->dispatches(); }
    };

    class device {
      private:
        gpu::vk::device m_native;
        gpu::vk::queue m_queue;
        std::string m_name;
        backend::limits m_limits;
        backend::facts m_facts;
        gpu::vk::shader_compiler m_compiler;
        bool m_joins_steps;
        std::vector<std::string> m_unused_tuning;
        std::unordered_map<std::string, gpu::vk::shader> m_shaders{};
        std::unordered_map<std::string, gpu::vk::compute_pipeline> m_pipelines{};
        std::string m_key{};

        device(const gpu::vk::device& native, const ml::vk::engine_options& options, backend::facts facts,
               std::vector<std::string> unused_tuning);

        [[nodiscard]] auto _shader_of(std::string_view kernel, std::uint32_t variant)
            -> std::expected<gpu::vk::shader, rei::error>;

      public:
        using allocation = gpu::vk::buffer;
        using ticket = gpu::vk::ticket;
        using recording = vk::recording;

        static constexpr auto out_of_memory = gpu::vk::error_code::out_of_memory;

        [[nodiscard]] static auto make(const gpu::vk::device& native, const ml::vk::engine_options& options)
            -> std::expected<vk::device, rei::error>;

        [[nodiscard]] auto native() const noexcept -> const gpu::vk::device& { return m_native; }
        [[nodiscard]] auto queue() const noexcept -> const gpu::vk::queue& { return m_queue; }
        [[nodiscard]] auto facts() const noexcept -> const backend::facts& { return m_facts; }
        [[nodiscard]] auto compiler() const noexcept -> const gpu::vk::shader_compiler& { return m_compiler; }
        [[nodiscard]] auto unused_tuning() const noexcept -> const std::vector<std::string>& {
            return m_unused_tuning;
        }

        template <typename MakeType>
        [[nodiscard]] auto pipeline(const std::string& key, const MakeType& make)
            -> std::expected<vk::known_pipeline, rei::error> {
            if (const auto found = m_pipelines.find(key); found != m_pipelines.end()) {
                return found->second;
            }

            return make()
                .and_then([&](const gpu::vk::compute_pipeline_options& options)
                              -> std::expected<gpu::vk::compute_pipeline, rei::error> {
                    return gpu::vk::compute_pipeline::make(m_native, options);
                })
                .transform([&](gpu::vk::compute_pipeline made) -> vk::known_pipeline {
                    return m_pipelines.emplace(key, std::move(made)).first->second;
                });
        }
        [[nodiscard]] auto pipeline_of(const backend::dispatch& dispatch)
            -> std::expected<vk::known_pipeline, rei::error>;

        [[nodiscard]] static auto memory_of(const gpu::vk::buffer& buffer) noexcept -> backend::memory;
        [[nodiscard]] static auto write(gpu::vk::buffer& buffer, std::span<const std::byte> content)
            -> std::expected<void, rei::error>;
        [[nodiscard]] static auto read(const backend::memory& memory, std::uint64_t offset,
                                       std::span<std::byte> into) -> std::expected<void, rei::error>;

        [[nodiscard]] auto limits() const noexcept -> backend::limits { return m_limits; }
        [[nodiscard]] auto allocate(std::uint64_t size, backend::use use) const
            -> std::expected<gpu::vk::buffer, rei::error>;
        [[nodiscard]] auto choose(const ml::array& array) const -> backend::chosen;
        auto join(backend::plan& plan) const -> void;

        [[nodiscard]] auto record(std::string_view name, backend::lender lender) -> vk::recording;
        [[nodiscard]] auto submit(vk::recording recording, std::span<const gpu::vk::ticket> after) const
            -> std::expected<gpu::vk::ticket, rei::error>;
        [[nodiscard]] auto wait(gpu::vk::ticket ticket) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto done(gpu::vk::ticket ticket) const noexcept -> bool;
        auto collect() const -> void;
    };

    static_assert(backend::runs_steps<vk::device> && backend::moves_bytes<vk::device> &&
                  backend::records_uploads<vk::recording>);

    [[nodiscard]] auto limits_of(const gpu::vk::device& device) -> backend::limits;
    [[nodiscard]] auto facts_of(std::span<const gpu::vk::feature> features,
                                std::span<const gpu::vk::cooperative_matrix_properties> matrices)
        -> backend::facts;
    [[nodiscard]] auto buffer_of(const backend::memory& memory) noexcept -> const gpu::vk::buffer&;
    [[nodiscard]] auto layout_of(const gpu::vk::device& device, std::size_t arrays)
        -> std::expected<gpu::vk::set_layout, rei::error>;

    auto record(vk::recording& recording, const nodes::kernel& node, std::span<const backend::tensor> inputs,
                std::span<const backend::tensor> results) -> backend::recorded;
} // namespace rei::ml::backend::vk
