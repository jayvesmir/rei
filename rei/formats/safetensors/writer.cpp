#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/core/utf8.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/formats/safetensors/detail.hpp"
#include "rei/ml/model.hpp"

namespace rei::formats::safetensors {
    namespace {
        struct layout {
            std::vector<std::byte> head;
            std::vector<std::reference_wrapper<const ml::model::entry>> tensors;
            std::uint64_t data_size;
        };

        auto append_quoted(std::string& text, std::string_view value) -> void {
            constexpr std::string_view escaped = "\"\\\b\f\n\r\t";
            constexpr std::string_view replacements = "\"\\bfnrt";

            text += '"';
            for (const auto unit : value) {
                if (const auto found = escaped.find(unit); found != std::string_view::npos) {
                    text += '\\';
                    text += replacements[found];
                } else if (static_cast<std::uint8_t>(unit) < 0x20) {
                    std::format_to(std::back_inserter(text), "\\u{:04x}", static_cast<std::uint8_t>(unit));
                } else {
                    text += unit;
                }
            }
            text += '"';
        }

        auto arrange(const ml::model& model) -> std::expected<layout, rei::error> {
            const auto entries = model.entries();
            for (auto index = 0uz; index < entries.size(); index++) {
                const auto& [name, tensor] = entries[index];
                if (!core::utf8::is_valid(name)) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("entry {} of the model has a name that is not UTF-8", index),
                    });
                }
                if (name == detail::metadata_key) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("entry {} of the model has the name the format keeps for its metadata",
                                    index),
                    });
                }
                if (!detail::shape_bits(tensor.dtype(), tensor.shape().extents())) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("entry {} of the model has a shape whose bits do not fit 64 bits", index),
                    });
                }
            }

            for (auto index = 0uz; const auto& [key, value] : model.metadata()) {
                if (!core::utf8::is_valid(key) || !core::utf8::is_valid(value)) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("metadata entry {} is not UTF-8", index),
                    });
                }

                index++;
            }

            auto tensors =
                std::vector<std::reference_wrapper<const ml::model::entry>>(entries.begin(), entries.end());
            std::ranges::sort(tensors,
                              [](const ml::model::entry& left, const ml::model::entry& right) -> bool {
                                  if (left.tensor.dtype() != right.tensor.dtype()) {
                                      return left.tensor.dtype() > right.tensor.dtype();
                                  }

                                  return left.name < right.name;
                              });

            auto text = std::string{"{"};
            auto separator = std::string_view{};
            if (!model.metadata().empty()) {
                append_quoted(text, detail::metadata_key);
                text += ":{";
                for (auto inner = std::string_view{}; const auto& [key, value] : model.metadata()) {
                    text += inner;
                    append_quoted(text, key);
                    text += ':';
                    append_quoted(text, value);
                    inner = ",";
                }
                text += '}';
                separator = ",";
            }

            auto offset = std::uint64_t{};
            for (const auto& entry : tensors) {
                const auto& [name, tensor] = entry.get();
                text += separator;
                append_quoted(text, name);
                std::format_to(std::back_inserter(text), R"(:{{"dtype":"{}","shape":[)",
                               detail::spellings[std::to_underlying(tensor.dtype())]);
                for (auto inner = std::string_view{}; const auto extent : tensor.shape().extents()) {
                    std::format_to(std::back_inserter(text), "{}{}", inner, extent);
                    inner = ",";
                }
                std::format_to(std::back_inserter(text), R"(],"data_offsets":[{},{}]}})", offset,
                               offset + tensor.bytes().size());

                offset += tensor.bytes().size();
                separator = ",";
            }
            text += '}';

            const auto padded =
                ((text.size() + detail::length_size - 1) / detail::length_size) * detail::length_size;
            if (padded > safetensors::parse_options{}.max_header_size) {
                return std::unexpected(rei::error{
                    formats::error_code::size_exceeded,
                    std::format("the header is {} bytes and the limit is {}", padded,
                                safetensors::parse_options{}.max_header_size),
                });
            }
            text.resize(padded, ' ');

            auto head = std::vector<std::byte>(detail::length_size);
            for (auto index = 0uz; index < detail::length_size; index++) {
                head[index] = static_cast<std::byte>(std::uint64_t{padded} >> (8 * index));
            }
            head.append_range(std::as_bytes(std::span{text}));

            return layout{.head = std::move(head), .tensors = std::move(tensors), .data_size = offset};
        }
    } // namespace

    auto serialize(const ml::model& model) -> std::expected<std::vector<std::byte>, rei::error> {
        auto arranged = arrange(model);
        if (!arranged) {
            return std::unexpected(arranged.error());
        }

        auto bytes = std::move(arranged->head);
        bytes.reserve(bytes.size() + arranged->data_size);
        for (const auto& entry : arranged->tensors) {
            bytes.append_range(entry.get().tensor.bytes());
        }

        return bytes;
    }

    auto save(const std::filesystem::path& file, const ml::model& model) -> std::expected<void, rei::error> {
        const auto arranged = arrange(model);
        if (!arranged) {
            return std::unexpected(arranged.error());
        }

        auto partial = file;
        partial += ".partial";

        errno = 0;
        auto output = std::ofstream{partial, std::ios::binary | std::ios::trunc};
        output.write(reinterpret_cast<const char*>(arranged->head.data()),
                     static_cast<std::streamsize>(arranged->head.size()));
        for (const auto& entry : arranged->tensors) {
            const auto bytes = entry.get().tensor.bytes();
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
        }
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
} // namespace rei::formats::safetensors
