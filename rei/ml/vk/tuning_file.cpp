#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/core/mapped_file.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/formats/json.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/tuning.hpp"
#include "rei/ml/vk/tuning_file.hpp"

namespace rei::ml::vk {
    namespace {
        namespace json = formats::json;

        constexpr auto version = std::uint32_t{1};

        auto text_in(const json::value& holder, std::string_view key) -> std::optional<std::string> {
            return holder.find(key)
                .and_then([](const json::value& value) -> std::optional<std::string_view> {
                    return value.as_string();
                })
                .transform([](std::string_view text) -> std::string { return std::string{text}; });
        }

        auto number_in(const json::value& holder, std::string_view key) -> std::optional<std::uint32_t> {
            return holder.find(key)
                .and_then([](const json::value& value) -> std::optional<std::uint64_t> {
                    return value.as_unsigned();
                })
                .and_then([](std::uint64_t number) -> std::optional<std::uint32_t> {
                    return std::in_range<std::uint32_t>(number)
                               ? std::optional{static_cast<std::uint32_t>(number)}
                               : std::nullopt;
                });
        }

        auto hash_in(const json::value& holder, std::string_view key) -> std::optional<std::uint64_t> {
            return text_in(holder, key)
                .and_then([](const std::string& digits) -> std::optional<std::uint64_t> {
                    auto hash = std::uint64_t{};
                    const auto* const end = digits.data() + digits.size();
                    const auto [parsed, failure] = std::from_chars(digits.data(), end, hash, 16);

                    return failure == std::errc{} && parsed == end ? std::optional{hash} : std::nullopt;
                });
        }

        auto operation_from(const json::value& value)
            -> std::expected<vk::tuned_operation, std::string_view> {
            auto operation = text_in(value, "operation");
            if (!operation) {
                return std::unexpected("operation");
            }
            auto kernel = text_in(value, "kernel");
            if (!kernel) {
                return std::unexpected("kernel");
            }
            const auto variant = number_in(value, "variant");
            if (!variant) {
                return std::unexpected("variant");
            }
            const auto lanes = number_in(value, "lanes");
            if (!lanes && value.find("lanes")) {
                return std::unexpected("lanes");
            }
            const auto shader = hash_in(value, "shader");
            if (!shader) {
                return std::unexpected("shader");
            }

            return vk::tuned_operation{
                .operation = std::move(*operation),
                .kernel = std::move(*kernel),
                .variant = *variant,
                .lanes = lanes,
                .shader = *shader,
            };
        }

        auto flaw_of(const vk::tuning& tuning) -> std::optional<std::string> {
            const auto is_readable = [](std::string_view text) -> bool {
                return std::ranges::none_of(text, [](char unit) -> bool {
                    return static_cast<std::uint8_t>(unit) < 0x20 || unit == 0x7F;
                });
            };
            if (!is_readable(tuning.device)) {
                return "the device's name has control characters";
            }

            auto known = std::unordered_set<std::string_view>{};
            for (auto i = 0uz; i < tuning.operations.size(); i++) {
                const auto& entry = tuning.operations[i];
                if (!is_readable(entry.operation) || !is_readable(entry.kernel)) {
                    return std::format("operations[{}] has control characters in a name", i);
                }
                if (!known.insert(entry.operation).second) {
                    return std::format("operations[{}] is the same operation as an earlier one", i);
                }
            }

            return std::nullopt;
        }

        auto table_from(const json::value& document) -> std::expected<vk::tuning, std::string> {
            const auto written = number_in(document, "version");
            if (!written) {
                return std::unexpected("it has no version, so it is no table of a tuner");
            }
            if (*written != version) {
                return std::unexpected(std::format("it has version {}, and {} is read", *written, version));
            }
            auto device = text_in(document, "device");
            if (!device) {
                return std::unexpected("its device is missing or no text");
            }
            const auto operations =
                document.find("operations")
                    .and_then([](const json::value& value) -> std::optional<std::span<const json::value>> {
                        return value.as_array();
                    });
            if (!operations) {
                return std::unexpected("its operations are missing or no array");
            }

            auto tuning = vk::tuning{.device = std::move(*device)};
            for (const auto& value : *operations) {
                auto entry = operation_from(value);
                if (!entry) {
                    return std::unexpected(std::format("operations[{}]: its {} is missing or of another kind",
                                                       tuning.operations.size(), entry.error()));
                }
                tuning.operations.push_back(std::move(*entry));
            }
            if (auto flaw = flaw_of(tuning)) {
                return std::unexpected(std::move(*flaw));
            }

            return tuning;
        }
    } // namespace

    auto open_tuning(const std::filesystem::path& file) -> std::expected<vk::tuning, rei::error> {
        const auto mapped = core::mapped_file::open(file);
        if (!mapped) {
            return std::unexpected(mapped.error());
        }

        const auto bytes = mapped->bytes();
        const auto document = json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
        if (!document) {
            const auto& error = document.error();
            return std::unexpected(rei::error{
                error.code(), std::format("{}:{}", core::detail::path_text(file), error.detail())});
        }

        return table_from(*document).transform_error([&](const std::string& reason) -> rei::error {
            return rei::error{formats::error_code::invalid_syntax,
                              std::format("{}: {}", core::detail::path_text(file), reason)};
        });
    }

    auto save_tuning(const std::filesystem::path& file, const vk::tuning& tuning)
        -> std::expected<void, rei::error> {
        if (const auto flaw = flaw_of(tuning)) {
            return std::unexpected(rei::error{ml::error_code::invalid_argument, *flaw});
        }

        const auto device = json::serialize(tuning.device);
        if (!device) {
            return std::unexpected(device.error());
        }
        auto text = std::format(R"({{"version":{},"device":{},"operations":[)", version, *device);
        for (auto separator = std::string_view{"\n"};
             const auto& [operation, kernel, variant, lanes, shader] : tuning.operations) {
            auto entry = json::object{{"operation", operation}, {"kernel", kernel}, {"variant", variant}};
            if (lanes) {
                entry.set("lanes", *lanes);
            }
            entry.set("shader", std::format("{:016x}", shader));

            const auto line = json::serialize(entry);
            if (!line) {
                return std::unexpected(line.error());
            }
            text += separator;
            text += *line;
            separator = ",\n";
        }
        text += "\n]}\n";

        auto partial = file;
        partial += ".partial";

        errno = 0;
        auto output = std::ofstream{partial, std::ios::binary | std::ios::trunc};
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        output.close();

        auto failure = std::error_code{};
        if (output.fail()) {
            failure = std::error_code{errno != 0 ? errno : EIO, std::generic_category()};
        } else {
            std::filesystem::rename(partial, file, failure);
        }

        if (failure) {
            auto ignored = std::error_code{};
            std::filesystem::remove(partial, ignored);
            return std::unexpected(rei::error{failure, "failed to write " + core::detail::path_text(file)});
        }

        return {};
    }
} // namespace rei::ml::vk
