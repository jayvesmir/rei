#pragma once

#include <memory>
#include <thread>

#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    class waiting_thread {
      private:
        struct line;

        std::shared_ptr<waiting_thread::line> m_line;
        std::jthread m_thread{};

      public:
        waiting_thread();
        waiting_thread(const waiting_thread&) = delete;
        auto operator=(const waiting_thread&) -> waiting_thread& = delete;
        ~waiting_thread();

        auto add(ml::wait_handler turn) -> void;
    };
} // namespace rei::ml::backend
