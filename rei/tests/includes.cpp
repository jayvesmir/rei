#include <config/config.hpp>
#include <rei/config/config.hpp>
#include <rei/core/error.hpp>
#include <rei/crypto/hash.hpp>
#include <rei/formats/json.hpp>
#include <rei/gpu/vk/format.hpp>
#include <rei/log/log.hpp>
#include <rei/media/image.hpp>
#include <rei/ml/array.hpp>
#include <rei/net/endpoint.hpp>
#include <rei/nsh/nsh.hpp>

#if defined(__APPLE__)
#include <rei/gpu/metal/device.hpp>
#include <rei/ml/backend/neural/unit.hpp>
#endif

#include "gtest/gtest.h"

#include "rei/log/log.hpp"

namespace {
    TEST(includes, a_projects_own_header_keeps_the_name_of_a_module) {
        auto settings = own::config::settings{};
        auto app = rei::config::command{"app"};
        app.option("port", settings.port);

        EXPECT_TRUE(app.apply({}));
        EXPECT_EQ(settings.port, 80);
    }
} // namespace
