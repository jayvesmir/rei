#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/main.hpp"
#include "rei/nsh/nsh.hpp"

namespace rei::nsh::tests {
    auto gave_up(std::string_view what) -> std::unexpected<rei::error> {
        return std::unexpected(rei::error{nsh::error_code::failed, std::format("{} gave up", what)});
    }

    auto failing_at_one(nsh::signal<std::int32_t> step) -> nsh::view {
        return nsh::view()
            .child(nsh::text([step] -> std::expected<std::string, rei::error> {
                return step.with([](std::int32_t now) -> std::expected<std::string, rei::error> {
                    if (now == 1) {
                        return tests::gave_up("a bound text");
                    }

                    return std::format("text {}", now);
                });
            }))
            .child(nsh::when(
                [step] -> std::expected<bool, rei::error> {
                    return step.with([](std::int32_t now) -> std::expected<bool, rei::error> {
                        if (now == 1) {
                            return tests::gave_up("a condition");
                        }

                        return true;
                    });
                },
                [] -> nsh::text { return nsh::text("branch kept"); },
                [] -> nsh::text { return nsh::text("branch dropped"); }))
            .child(nsh::when(
                [step] -> std::expected<bool, rei::error> {
                    return step.with([](std::int32_t now) -> std::expected<bool, rei::error> {
                        if (now == 1) {
                            return tests::gave_up("a lone condition");
                        }

                        return true;
                    });
                },
                [] -> nsh::text { return nsh::text("lone branch kept"); }))
            .child(nsh::each(
                [step] -> std::expected<std::vector<std::string>, rei::error> {
                    return step.with(
                        [](std::int32_t now) -> std::expected<std::vector<std::string>, rei::error> {
                            if (now == 1) {
                                return tests::gave_up("a list");
                            }
                            if (now == 0) {
                                return std::vector<std::string>{"a", "b"};
                            }

                            return std::vector<std::string>{"a", "b", "c"};
                        });
                },
                [](const std::string& item) -> std::string { return item; },
                [](nsh::read_signal<std::string> item, nsh::read_signal<std::size_t>) -> nsh::text {
                    return nsh::text([item] -> std::expected<std::string, rei::error> {
                        return item.with(
                            [](const std::string& name) -> std::string { return "row " + name; });
                    });
                }))
            .child(nsh::dynamic([step] -> std::expected<nsh::element, rei::error> {
                return step.with([](std::int32_t now) -> std::expected<nsh::element, rei::error> {
                    if (now == 1) {
                        return tests::gave_up("a builder");
                    }

                    return nsh::text(std::format("dynamic {}", now));
                });
            }))
            .child(nsh::view()
                       .tw([step] -> std::expected<std::string, rei::error> {
                           return step.with([](std::int32_t now) -> std::expected<std::string, rei::error> {
                               if (now == 1) {
                                   return tests::gave_up("bound classes");
                               }

                               return now == 0 ? "w-10 h-4" : "w-20 h-4";
                           });
                       })
                       .child(nsh::text("classes")))
            .child(nsh::view()
                       .style("width",
                              [step] -> std::expected<float, rei::error> {
                                  return step.with([](std::int32_t now) -> std::expected<float, rei::error> {
                                      if (now == 1) {
                                          return tests::gave_up("a bound style");
                                      }

                                      return now == 0 ? 30.0F : 60.0F;
                                  });
                              })
                       .child(nsh::text("styled")))
            .child(nsh::input().value([step] -> std::expected<std::string, rei::error> {
                return step.with([](std::int32_t now) -> std::expected<std::string, rei::error> {
                    if (now == 1) {
                        return tests::gave_up("a bound value");
                    }

                    return std::format("value {}", now);
                });
            }));
    }

    auto failing_always() -> nsh::view {
        return nsh::view()
            .child(nsh::when(
                [] -> std::expected<bool, rei::error> { return tests::gave_up("a first condition"); },
                [] -> nsh::text { return nsh::text("first then"); },
                [] -> nsh::text { return nsh::text("first otherwise"); }))
            .child(nsh::each([] -> std::vector<std::string> { return {"x", "y"}; },
                             [](const std::string& item) -> std::string { return item; },
                             [](nsh::read_signal<std::string> item,
                                nsh::read_signal<std::size_t>) -> std::expected<nsh::text, rei::error> {
                                 return item.with(
                                     [](const std::string& name) -> std::expected<nsh::text, rei::error> {
                                         if (name == "y") {
                                             return tests::gave_up("a row");
                                         }

                                         return nsh::text("row " + name);
                                     });
                             }))
            .child(nsh::catch_error(
                [] -> std::expected<nsh::text, rei::error> { return tests::gave_up("a guarded view"); },
                [](const rei::error&) -> nsh::text { return nsh::text("fallback shown"); }));
    }
} // namespace rei::nsh::tests

namespace rei::nsh {
    auto make_app() -> nsh::app {
        auto heard = std::make_shared<std::optional<nsh::signal<std::string>>>();
        return nsh::app{
            .root = [heard] -> nsh::view {
                auto step = nsh::signal{std::int32_t{0}};
                heard->emplace("heard nothing");
                auto shortcut = nsh::menu_item("Broken").shortcut("mod+no such key").error();
                auto effected = nsh::effect([step] -> std::expected<void, rei::error> {
                    return step.with([](std::int32_t now) -> std::expected<void, rei::error> {
                        if (now == 1) {
                            return tests::gave_up("an effect");
                        }

                        return {};
                    });
                });

                return nsh::view()
                    .child(nsh::text(effected ? "effect made" : "effect not made"))
                    .child(nsh::text(**heard))
                    .child(nsh::text(shortcut ? "the shortcut was refused" : "the shortcut was taken"))
                    .child(tests::failing_at_one(step))
                    .child(tests::failing_always())
                    .child(nsh::view()
                               .on_press([step] -> std::expected<void, rei::error> {
                                   return step.update([](std::int32_t& now) -> void { now++; });
                               })
                               .child(nsh::text("next")))
                    .child(nsh::view()
                               .on_press([] -> std::expected<void, rei::error> {
                                   return tests::gave_up("a listener");
                               })
                               .child(nsh::text("fail")));
            },
            .options =
                {
                    .on_error = [heard](const rei::error& failure) -> std::expected<void, rei::error> {
                        if (failure.detail() != "a listener gave up") {
                            return {};
                        }

                        return (*heard)->set("the handler heard the listener");
                    },
                },
        };
    }
} // namespace rei::nsh
