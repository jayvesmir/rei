#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/vocabulary.hpp"

namespace rei::gpu::vk {
    struct shader_binding {
        std::uint32_t set;
        std::uint32_t binding;
        vk::descriptor_type type;
        std::uint32_t count;
        bool writable;
        std::string name;
    };

    class shader {
      private:
        friend class compute_pipeline;
        friend class graphics_pipeline;
        friend class set_layout;

        struct state;

        std::shared_ptr<const shader::state> m_state;

        explicit shader(std::shared_ptr<const shader::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(std::span<const std::uint32_t> spirv,
                                       std::string_view entry_point = {})
            -> std::expected<vk::shader, rei::error>;
        [[nodiscard]] static auto load(const std::filesystem::path& file, std::string_view entry_point = {})
            -> std::expected<vk::shader, rei::error>;

        [[nodiscard]] auto stage() const noexcept -> vk::shader_stage;
        [[nodiscard]] auto entry_point() const noexcept -> std::string_view;
        [[nodiscard]] auto local_size() const noexcept -> vk::extent;
        [[nodiscard]] auto shared_memory() const noexcept -> std::uint64_t;
        [[nodiscard]] auto bindings() const noexcept -> std::span<const vk::shader_binding>;
        [[nodiscard]] auto spirv() const noexcept -> std::span<const std::uint32_t>;
    };

    struct shader_compiler_options {
        std::filesystem::path library{};
        std::vector<std::filesystem::path> search_paths{};
    };

    class shader_compiler {
      private:
        struct state;

        std::shared_ptr<shader_compiler::state> m_state;

        [[nodiscard]] auto _load(const std::filesystem::path& file,
                                 std::span<const std::string_view> entry_points) const
            -> std::expected<std::vector<vk::shader>, rei::error>;
        [[nodiscard]] auto _load(std::span<const std::byte> data,
                                 std::span<const std::string_view> entry_points) const
            -> std::expected<std::vector<vk::shader>, rei::error>;

        template <std::size_t count>
        static auto _take(std::vector<vk::shader> shaders) -> std::array<vk::shader, count> {
            return [&]<std::size_t... index>(std::index_sequence<index...>) -> std::array<vk::shader, count> {
                return {std::move(shaders[index])...};
            }(std::make_index_sequence<count>{});
        }

      public:
        explicit shader_compiler(std::filesystem::path library = {});
        explicit shader_compiler(vk::shader_compiler_options options);

        [[nodiscard]] auto version() const -> std::expected<std::string, rei::error>;

        [[nodiscard]] auto compile(const std::filesystem::path& file, std::string_view entry_point = {}) const
            -> std::expected<std::vector<std::uint32_t>, rei::error>;
        [[nodiscard]] auto compile(std::span<const std::byte> data, std::string_view entry_point = {}) const
            -> std::expected<std::vector<std::uint32_t>, rei::error>;

        [[nodiscard]] auto load(const std::filesystem::path& file, std::string_view entry_point = {}) const
            -> std::expected<vk::shader, rei::error>;
        [[nodiscard]] auto load(std::span<const std::byte> data, std::string_view entry_point = {}) const
            -> std::expected<vk::shader, rei::error>;

        template <typename... NameTypes>
            requires(sizeof...(NameTypes) > 1 &&
                     (std::convertible_to<const NameTypes&, std::string_view> && ...))
        [[nodiscard]] auto load(const std::filesystem::path& file, const NameTypes&... entry_points) const
            -> std::expected<std::array<vk::shader, sizeof...(NameTypes)>, rei::error> {
            return _load(file, std::array<std::string_view, sizeof...(NameTypes)>{entry_points...})
                .transform(&shader_compiler::_take<sizeof...(NameTypes)>);
        }

        template <typename... NameTypes>
            requires(sizeof...(NameTypes) > 1 &&
                     (std::convertible_to<const NameTypes&, std::string_view> && ...))
        [[nodiscard]] auto load(std::span<const std::byte> data, const NameTypes&... entry_points) const
            -> std::expected<std::array<vk::shader, sizeof...(NameTypes)>, rei::error> {
            return _load(data, std::array<std::string_view, sizeof...(NameTypes)>{entry_points...})
                .transform(&shader_compiler::_take<sizeof...(NameTypes)>);
        }

        [[nodiscard]] auto load_all(const std::filesystem::path& file) const
            -> std::expected<std::vector<vk::shader>, rei::error>;
        [[nodiscard]] auto load_all(std::span<const std::byte> data) const
            -> std::expected<std::vector<vk::shader>, rei::error>;
    };
} // namespace rei::gpu::vk
