#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::tests {
    using host_memory = std::shared_ptr<std::vector<std::byte>>;
    using host_step = std::function<auto()->void>;

    struct host_submission {
        std::vector<tests::host_step> steps{};
        std::vector<std::uint64_t> after{};
    };

    struct host {
        std::uint64_t room{std::uint64_t{1} << 40U};
        std::vector<std::weak_ptr<std::vector<std::byte>>> allocated{};
        std::vector<tests::host_submission> submissions{};
        std::atomic<std::uint64_t> finished{};
        std::atomic<std::uint64_t> held_back_after{std::numeric_limits<std::uint64_t>::max()};
        std::optional<std::uint64_t> fails{};
        std::function<auto()->void> meanwhile{};

        auto finish_until(std::uint64_t submission) -> void {
            held_back_after = submission;
            held_back_after.notify_all();
        }
    };

    class host_recording {
      private:
        struct numbers {
            tests::host_memory owner{};
            std::vector<std::reference_wrapper<float>> places{};
        };

        backend::lender m_lender;
        bool m_computes_at_once;
        std::vector<tests::host_step> m_steps{};

        static auto _numbers_of(const backend::tensor& tensor) -> host_recording::numbers {
            const auto& [engine, memory, wrapped, offset, strides, path, submission] = tensor.storage;
            const auto all = std::span{
                reinterpret_cast<float*>(memory.bytes.data()),
                memory.bytes.size() / sizeof(float),
            };
            auto found = host_recording::numbers{};
            if (memory.owner) {
                found.owner = *static_cast<const tests::host_memory*>(memory.owner.get());
            }
            for (auto index = std::uint64_t{}; index < backend::elements(tensor.extents); index++) {
                auto place = offset;
                auto rest = index;
                for (auto axis = tensor.extents.size(); axis > 0; axis--) {
                    place += rest % tensor.extents[axis - 1] * strides[axis - 1];
                    rest /= tensor.extents[axis - 1];
                }
                found.places.emplace_back(all[place]);
            }

            return found;
        }

        auto _do(tests::host_step step) -> backend::recorded {
            if (m_computes_at_once) {
                step();
            } else {
                m_steps.push_back(std::move(step));
            }

            return {};
        }

      public:
        host_recording(backend::lender lender, bool computes_at_once)
            : m_lender(std::move(lender)), m_computes_at_once(computes_at_once) {}

        auto ready([[maybe_unused]] std::span<const backend::tensor> operands) -> void {
            m_lender.pass_ended();
        }

        auto compute(const backend::work& work) -> backend::recorded {
            const auto function = std::get<ml::detail::nodes::binary>(work.node.get());
            return _do([function, left = _numbers_of(work.reads[0]), right = _numbers_of(work.reads[1]),
                        result = _numbers_of(work.results[0])] -> void {
                for (const auto& [onto, one, other] :
                     std::views::zip(result.places, left.places, right.places)) {
                    onto.get() = function == ml::detail::nodes::binary::add ? one.get() + other.get()
                                                                            : one.get() * other.get();
                }
            });
        }

        auto copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded {
            return _do([from = _numbers_of(source), onto = _numbers_of(result)] -> void {
                for (const auto& [place, number] : std::views::zip(onto.places, from.places)) {
                    place.get() = number.get();
                }
            });
        }

        [[nodiscard]] auto dispatches() const noexcept -> std::size_t { return m_steps.size(); }
        [[nodiscard]] auto steps() && -> std::vector<tests::host_step> { return std::move(m_steps); }
    };

    class host_device {
      private:
        std::shared_ptr<tests::host> m_host;
        backend::limits m_limits;

      public:
        using allocation = tests::host_memory;
        using ticket = std::uint64_t;
        using recording = tests::host_recording;

        static constexpr auto out_of_memory = std::errc::not_enough_memory;

        host_device(std::shared_ptr<tests::host> host, const backend::limits& limits)
            : m_host(std::move(host)), m_limits(limits) {}

        [[nodiscard]] static auto memory_of(const tests::host_memory& memory) -> backend::memory {
            return {
                .handle = reinterpret_cast<std::uintptr_t>(memory->data()),
                .size = memory->size(),
                .bytes = *memory,
            };
        }
        [[nodiscard]] static auto write(tests::host_memory& memory, std::span<const std::byte> content)
            -> std::expected<void, rei::error> {
            std::ranges::copy(content, memory->begin());
            return {};
        }
        [[nodiscard]] static auto read(const backend::memory& memory, std::uint64_t offset,
                                       std::span<std::byte> into) -> std::expected<void, rei::error> {
            std::ranges::copy(memory.bytes.subspan(offset, into.size()), into.begin());
            return {};
        }

        [[nodiscard]] auto limits() const noexcept -> backend::limits { return m_limits; }
        [[nodiscard]] auto allocate(std::uint64_t size, [[maybe_unused]] backend::use use) const
            -> std::expected<tests::host_memory, rei::error> {
            auto taken = std::uint64_t{};
            for (const auto& each : m_host->allocated) {
                if (const auto memory = each.lock()) {
                    taken += memory->size();
                }
            }
            if (taken + size > m_host->room) {
                return std::unexpected(rei::error{make_error_code(out_of_memory), "the host is full"});
            }

            auto memory = std::make_shared<std::vector<std::byte>>(size, std::byte{0x7F});
            m_host->allocated.push_back(memory);
            return memory;
        }

        [[nodiscard]] static auto choose([[maybe_unused]] const ml::array& array) -> backend::chosen {
            return backend::choice{};
        }
        auto join([[maybe_unused]] backend::plan& plan) const -> void {}

        [[nodiscard]] auto record([[maybe_unused]] std::string_view name, backend::lender lender) const
            -> tests::host_recording {
            return {std::move(lender), m_limits.computes_at_once};
        }
        [[nodiscard]] auto submit(tests::host_recording recording, std::span<const std::uint64_t> after) const
            -> std::expected<std::uint64_t, rei::error> {
            if (const auto meanwhile = std::exchange(m_host->meanwhile, {})) {
                meanwhile();
            }
            m_host->submissions.push_back({
                .steps = std::move(recording).steps(),
                .after = {after.begin(), after.end()},
            });
            return m_host->submissions.size();
        }
        [[nodiscard]] auto wait(std::uint64_t ticket) const -> std::expected<void, rei::error> {
            auto last = m_host->held_back_after.load();
            while (last < ticket) {
                m_host->held_back_after.wait(last);
                last = m_host->held_back_after;
            }

            while (m_host->finished < ticket) {
                for (const auto& step : std::exchange(m_host->submissions[m_host->finished].steps, {})) {
                    step();
                }
                m_host->finished++;
            }
            if (m_host->fails && *m_host->fails <= ticket) {
                return std::unexpected(
                    rei::error{std::make_error_code(std::errc::io_error), "the submission failed"});
            }

            return {};
        }
        [[nodiscard]] auto done(std::uint64_t ticket) const noexcept -> bool {
            return m_host->finished >= ticket;
        }
        auto collect() const -> void {}
    };

    static_assert(backend::runs_steps<tests::host_device> &&
                  !backend::records_uploads<tests::host_recording>);
} // namespace rei::ml::tests
