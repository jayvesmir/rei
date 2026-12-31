#include <cstdlib>
#include <optional>
#include <string>
#include <utility>

#include "rei/config/config.hpp"
#include "rei/formats/json.hpp"
#include "rei/log/log.hpp"
#include "rei/net/http/client.hpp"

namespace http = rei::net::http;
namespace json = rei::formats::json;

auto main(int argc, char** argv) -> int {
    auto name = std::string{"world"};
    auto url = std::optional<std::string>{};

    auto app = rei::config::command{"hello", {.help = "Greets somebody in JSON"}};
    app.option("name", name, {.help = "Who is greeted"});
    app.option("url", url, {.help = "Where the greeting is posted, or none to only print it"});
    if (auto loaded = app.load(argc, argv); !loaded) {
        return app.report(loaded.error());
    }

    const auto greeting = json::serialize(json::object{{"hello", name}});
    if (!greeting) {
        rei::log::error("no greeting: {}", greeting.error());
        return EXIT_FAILURE;
    }

    rei::log::info("{}", *greeting);
    if (!url) {
        return EXIT_SUCCESS;
    }

    auto client = http::client{};
    const auto answer = client.send({
        .method = "POST",
        .url = *url,
        .headers = {{"content-type", "application/json"}},
        .body = *greeting,
    });
    if (!answer) {
        rei::log::error("no answer from {}: {}", *url, answer.error());
        return EXIT_FAILURE;
    }

    rei::log::info("{} answered {}", *url, std::to_underlying(answer->status));
}
