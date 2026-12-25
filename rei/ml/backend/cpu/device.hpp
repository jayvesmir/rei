#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend::cpu {
    struct block {
        cpu::scratch<std::byte> bytes;
        std::uint64_t size;
    };

    class recording {
      private:
        struct straight_copy {
            backend::tensor turned;
            backend::tensor straight;
            cpu::scratch<std::byte> bytes;
        };

        std::reference_wrapper<cpu::thread_pool> m_pool;
        cpu::product_options m_products;
        backend::lender m_lender;
        std::unique_ptr<cpu::spinning> m_awake;
        std::vector<recording::straight_copy> m_straight{};

        auto _straight(const backend::tensor& turned) -> cpu::view;

      public:
        recording(cpu::thread_pool& pool, const cpu::product_options& products, backend::lender lender);

        auto ready(std::span<const backend::tensor> operands) const -> void;
        auto compute(const backend::work& work) -> backend::recorded;
        auto copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded;
        [[nodiscard]] static auto dispatches() noexcept -> std::size_t { return 0; }
    };

    class device {
      private:
        std::unique_ptr<cpu::thread_pool> m_pool;
        cpu::product_options m_products;
        backend::limits m_limits;
        std::string m_name;

        auto _copy_what_products_read_turned(backend::plan& plan) const -> void;

      public:
        using allocation = cpu::block;
        using ticket = std::monostate;
        using recording = cpu::recording;

        static constexpr auto out_of_memory = std::errc::not_enough_memory;

        device(std::size_t threads, ml::preference prefer);

        [[nodiscard]] auto name() const noexcept -> std::string_view { return m_name; }
        [[nodiscard]] auto threads() const noexcept -> std::size_t { return m_pool->threads(); }

        [[nodiscard]] static auto memory_of(const cpu::block& block) noexcept -> backend::memory;
        [[nodiscard]] static auto write(cpu::block& block, std::span<const std::byte> content)
            -> std::expected<void, rei::error>;
        [[nodiscard]] static auto read(const backend::memory& memory, std::uint64_t offset,
                                       std::span<std::byte> into) -> std::expected<void, rei::error>;

        [[nodiscard]] auto limits() const noexcept -> backend::limits { return m_limits; }
        [[nodiscard]] static auto allocate(std::uint64_t size, backend::use use)
            -> std::expected<cpu::block, rei::error>;
        [[nodiscard]] auto choose(const ml::array& array) const -> backend::chosen;
        auto join(backend::plan& plan) const -> void;

        [[nodiscard]] auto record(std::string_view name, backend::lender lender) const -> cpu::recording;
        [[nodiscard]] static auto submit(cpu::recording recording, std::span<const device::ticket> after)
            -> std::expected<device::ticket, rei::error>;
        [[nodiscard]] static auto wait(device::ticket ticket) -> std::expected<void, rei::error>;
        [[nodiscard]] static auto done(device::ticket ticket) noexcept -> bool;
        static auto collect() noexcept -> void {}
    };

    static_assert(backend::runs_steps<cpu::device> && !backend::records_uploads<cpu::recording>);
} // namespace rei::ml::backend::cpu
