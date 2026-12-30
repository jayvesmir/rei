#include "rei/ml/backend/waiting.hpp"

#include <condition_variable>
#include <deque>
#include <expected>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    struct waiting_thread::line {
        static inline thread_local line* served_here{nullptr};

        std::mutex mutex{};
        std::condition_variable changed{};
        std::deque<ml::wait_handler> turns{};
        bool ends{false};

        std::shared_ptr<std::mutex> rings{line::shared_by_all()};
        const line* waits_for{nullptr};

        [[nodiscard]] static auto shared_by_all() -> std::shared_ptr<std::mutex> {
            static const auto mutex = std::make_shared<std::mutex>();
            return mutex;
        }

        static auto this_thread_waits_for(const line* other) -> bool {
            if (served_here == nullptr) {
                return true;
            }

            const auto lock = std::scoped_lock{*served_here->rings};
            for (const auto* each = other; each != nullptr; each = each->waits_for) {
                if (each == served_here) {
                    return false;
                }
            }
            served_here->waits_for = other;

            return true;
        }

        auto serve() -> void {
            auto lock = std::unique_lock{mutex};
            while (true) {
                changed.wait(lock, [&] -> bool { return ends || !turns.empty(); });
                if (turns.empty()) {
                    return;
                }

                auto turn = std::move(turns.front());
                turns.pop_front();
                lock.unlock();
                turn({});
                turn = nullptr;
                lock.lock();
            }
        }
    };

    waiting_thread::waiting_thread() : m_line(std::make_shared<waiting_thread::line>()) {}

    waiting_thread::~waiting_thread() {
        {
            const auto lock = std::scoped_lock{m_line->mutex};
            m_line->ends = true;
        }
        m_line->changed.notify_one();
        if (!m_thread.joinable()) {
            return;
        }

        if (line::this_thread_waits_for(m_line.get())) {
            m_thread.join();
            line::this_thread_waits_for(nullptr);
        } else {
            m_line->serve();
            m_thread.detach();
        }
    }

    auto waiting_thread::add(ml::wait_handler turn) -> void {
        auto lock = std::unique_lock{m_line->mutex};
        if (!m_thread.joinable()) {
#if defined(__cpp_exceptions)
            try {
#endif
                m_thread = std::jthread{[line = m_line] -> void {
                    line::served_here = line.get();
                    line->serve();
                }};
#if defined(__cpp_exceptions)
            } catch (const std::system_error& error) {
                lock.unlock();
                turn(std::unexpected(rei::error{error.code(), "the engine gets no thread to wait in"}));
                return;
            }
#endif
        }

        m_line->turns.push_back(std::move(turn));
        m_line->changed.notify_one();
    }
} // namespace rei::ml::backend
