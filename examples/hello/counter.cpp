#include <cstdint>
#include <expected>
#include <format>
#include <string>

#include "rei/nsh/main.hpp"
#include "rei/nsh/nsh.hpp"

namespace nsh = rei::nsh;

auto counter() -> nsh::view {
    auto count = nsh::signal{std::int32_t{0}};

    return nsh::view()
        .tw("p-4 gap-2 items-center")
        .child(nsh::text([count] -> std::expected<std::string, rei::error> {
            return count.with(
                [](std::int32_t value) -> std::string { return std::format("pressed {} times", value); });
        }))
        .child(nsh::button()
                   .on_press([count] -> std::expected<void, rei::error> {
                       return count.update([](std::int32_t& value) -> void { value++; });
                   })
                   .child(nsh::text("press")));
}

auto rei::nsh::make_app() -> rei::nsh::app {
    return {.root = counter, .options = {.title = "counter"}};
}
