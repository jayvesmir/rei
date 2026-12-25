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
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/vk/pool.hpp"

namespace rei::ml::vk {
    struct engine_options;
} // namespace rei::ml::vk

namespace rei::ml::backend::vk {
    using hole_source = std::function<auto(std::uint64_t size)->std::optional<backend::lent_memory>>;
    using known_pipeline = std::reference_wrapper<const gpu::vk::compute_pipeline>;

    struct resources {
        gpu::vk::device device;
        gpu::vk::queue queue;
        backend::facts facts;
        std::uint64_t engine;
        std::shared_ptr<vk::buffer_pool> pool;
        gpu::vk::shader_compiler compiler;
        bool joins_steps{true};
        bool fuse{true};
        bool overwrite_freed{false};
        std::vector<std::string> unused_tuning{};
        std::unordered_map<std::string, gpu::vk::shader> shaders{};
        std::unordered_map<std::string, gpu::vk::compute_pipeline> pipelines{};
    };

    [[nodiscard]] auto limits_of(const gpu::vk::device& device) -> backend::buffer_limits;
    [[nodiscard]] auto facts_of(std::span<const gpu::vk::feature> features,
                                std::span<const gpu::vk::cooperative_matrix_properties> matrices)
        -> backend::facts;
    [[nodiscard]] auto resources_of(const gpu::vk::device& device, const ml::vk::engine_options& options)
        -> std::expected<vk::resources, rei::error>;

    class target {
      private:
        struct open_pass {
            gpu::vk::compute_pass pass;

            explicit open_pass(gpu::vk::commands& commands)
                : pass(commands.compute({.concurrent = true, .name = "kernels"})) {}
        };

        vk::resources& m_resources;
        std::string m_name;
        gpu::vk::commands m_commands;
        vk::hole_source m_holes;
        std::optional<target::open_pass> m_open{};
        std::size_t m_dispatches{};
        std::string m_key{};
        std::vector<gpu::vk::descriptor> m_descriptors{};

        [[nodiscard]] auto _key_of(const backend::program& program) -> const std::string&;
        auto _shader_of(std::string_view kernel, std::uint32_t variant)
            -> std::expected<gpu::vk::shader, rei::error>;
        auto _pipeline_of(const backend::dispatch& dispatch) -> std::expected<vk::known_pipeline, rei::error>;

      public:
        target(vk::resources& resources, std::string_view name, vk::hole_source holes);
        target(const target&) = delete;
        auto operator=(const target&) -> target& = delete;

        [[nodiscard]] auto resources() const noexcept -> vk::resources& { return m_resources; }
        [[nodiscard]] auto commands() noexcept -> gpu::vk::commands& { return m_commands; }
        [[nodiscard]] auto dispatches() const noexcept -> std::size_t { return m_dispatches; }
        auto take_part() -> gpu::vk::commands;

        template <typename MakeType>
        auto pipeline(const std::string& key, const MakeType& make)
            -> std::expected<vk::known_pipeline, rei::error> {
            auto& pipelines = m_resources.pipelines;
            if (const auto found = pipelines.find(key); found != pipelines.end()) {
                return found->second;
            }

            return make()
                .and_then([&](const gpu::vk::compute_pipeline_options& options)
                              -> std::expected<gpu::vk::compute_pipeline, rei::error> {
                    return gpu::vk::compute_pipeline::make(m_resources.device, options);
                })
                .transform([&](gpu::vk::compute_pipeline made) -> vk::known_pipeline {
                    return pipelines.emplace(key, std::move(made)).first->second;
                });
        }

        auto lend(std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error>;
        auto run(const backend::dispatch& dispatch) -> backend::recorded;
        auto run(const gpu::vk::compute_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                 std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void;
        auto wait_for_writes() -> void;
    };

    static_assert(backend::runs_kernels<vk::target>);

    [[nodiscard]] auto memory_of(std::shared_ptr<const gpu::vk::buffer> buffer) -> backend::memory;
    [[nodiscard]] auto buffer_of(const backend::memory& memory) noexcept -> const gpu::vk::buffer&;
    [[nodiscard]] auto write(const backend::memory& memory, std::span<const std::byte> content)
        -> std::expected<void, rei::error>;

    [[nodiscard]] auto layout_of(const gpu::vk::device& device, std::size_t arrays)
        -> std::expected<gpu::vk::set_layout, rei::error>;

    class recording {
      private:
        std::unique_ptr<vk::target> m_target;
        backend::recorder m_recorder;

      public:
        recording(vk::resources& resources, std::string_view name, vk::hole_source holes = {});

        [[nodiscard]] auto target() noexcept -> vk::target& { return *m_target; }
        [[nodiscard]] auto recorder() noexcept -> backend::recorder& { return m_recorder; }

        auto commands() -> gpu::vk::commands&;
        auto take_part() -> gpu::vk::commands;
    };

    auto record(vk::recording& recording, const nodes::kernel& node, std::span<const backend::tensor> inputs,
                std::span<const backend::tensor> results) -> backend::recorded;
} // namespace rei::ml::backend::vk
