#include <cstdint>
#include <expected>
#include <format>
#include <string>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/testing.hpp"

#if defined(__cpp_exceptions)
#error "this translation unit is built without exceptions"
#endif

namespace rei::nsh::tests {
    TEST(nsh_no_exceptions, a_press_updates_a_bound_text) {
        auto app = nsh::testing::headless::start([] -> nsh::view {
            auto count = nsh::signal{0};

            return nsh::view()
                .child(nsh::catch_error(
                    [=] -> nsh::region {
                        return nsh::when(
                            [=] -> std::expected<bool, rei::error> {
                                return count.with([](std::int32_t value) -> bool { return value >= 0; });
                            },
                            [=] -> nsh::text {
                                return nsh::text([=] -> std::expected<std::string, rei::error> {
                                    return count.with([](std::int32_t value) -> std::string {
                                        return std::format("count {}", value);
                                    });
                                });
                            });
                    },
                    [](const rei::error& error) -> nsh::text { return nsh::text(error.detail()); }))
                .child(nsh::view()
                           .on_press([=] -> std::expected<void, rei::error> {
                               return count.update([](std::int32_t& value) -> void { value++; });
                           })
                           .child(nsh::text("add")));
        });
        ASSERT_TRUE(app) << app.error();

        auto step = app->wait_for("count 0");
        ASSERT_TRUE(step) << step.error();
        step = app->press("add");
        ASSERT_TRUE(step) << step.error();
        step = app->shows("count 1");
        EXPECT_TRUE(step) << step.error();
    }
} // namespace rei::nsh::tests
