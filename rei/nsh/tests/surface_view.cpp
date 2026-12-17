#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/nsh/nsh.hpp"
#include "rei/nsh/vk.hpp"

namespace rei::nsh::tests {
    namespace {
        template <typename Element>
        concept takes_children = requires(Element made) { std::move(made).child(nsh::text("kid")); };

        static_assert(!std::is_constructible_v<nsh::native_surface, const rei_nsh_surface*>);
        static_assert(!takes_children<nsh::surface_view>);
    } // namespace

    TEST(nsh_surface_view, is_refused_in_either_layer_where_the_backend_has_no_surface) {
        for (const auto layer : {nsh::surface_layer::over_content, nsh::surface_layer::under_content}) {
            auto extensions = std::vector<std::string>{};
            const auto made = nsh::surface_view(
                [&extensions](const nsh::native_surface& given) -> void {
                    extensions = nsh::vk::instance_extensions(given);
                },
                layer);
            EXPECT_TRUE(extensions.empty());

#if REI_NSH_BACKEND <= 1
            ASSERT_TRUE(made.error());
            EXPECT_EQ(made.error()->code(), nsh::error_code::no_backend);
            EXPECT_TRUE(made.error()->detail().contains("--@rei//rei/nsh:backend=gtk")) << *made.error();
#else
            EXPECT_FALSE(made.error()) << *made.error();
#endif
        }
    }
} // namespace rei::nsh::tests
