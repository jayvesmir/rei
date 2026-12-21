#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/mapped_file.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/formats/json.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/formats/safetensors/detail.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::formats::safetensors {
    namespace {
        constexpr auto reference_max_depth = 127uz;
        constexpr std::string_view byte_order_mark = "\xEF\xBB\xBF";

        struct header_tensor {
            std::string_view name;
            ml::dtype dtype;
            std::vector<std::uint64_t> extents;
            std::uint64_t begin;
            std::uint64_t end;
            std::size_t position;
        };
    } // namespace

    auto parse(std::span<const std::byte> data, const safetensors::parse_options& options)
        -> std::expected<ml::model, rei::error> {
        if (data.size() < detail::length_size) {
            return std::unexpected(rei::error{
                formats::error_code::invalid_syntax,
                std::format("the file is {} bytes and a header length takes {}", data.size(),
                            detail::length_size),
            });
        }

        auto length = std::uint64_t{};
        for (auto index = 0uz; index < detail::length_size; index++) {
            length |= std::to_integer<std::uint64_t>(data[index]) << (8 * index);
        }

        if (length > options.max_header_size) {
            return std::unexpected(rei::error{
                formats::error_code::size_exceeded,
                std::format("the header is {} bytes and the limit is {}", length, options.max_header_size),
            });
        }
        if (length > data.size() - detail::length_size) {
            return std::unexpected(rei::error{
                formats::error_code::invalid_syntax,
                std::format("the header is {} bytes and {} follow its length", length,
                            data.size() - detail::length_size),
            });
        }

        const auto header_bytes = data.subspan(detail::length_size, static_cast<std::size_t>(length));
        const auto header =
            std::string_view{reinterpret_cast<const char*>(header_bytes.data()), header_bytes.size()};
        const auto payload = data.subspan(detail::length_size + header_bytes.size());

        if (header.starts_with(byte_order_mark)) {
            return std::unexpected(rei::error{formats::error_code::invalid_syntax, "header 1:1"});
        }

        const auto document = json::parse(header, {.max_depth = reference_max_depth});
        if (!document) {
            const auto& reason = document.error().detail();
            auto position = std::string_view{reason}.substr(0, reason.find_first_not_of("0123456789:"));
            if (position.ends_with(':')) {
                position.remove_suffix(1);
            }

            return std::unexpected(rei::error{document.error().code(), std::format("header {}", position)});
        }

        const auto root = document->as_object();
        if (!root) {
            return std::unexpected(rei::error{
                formats::error_code::invalid_syntax,
                "the header is not a JSON object",
            });
        }

        const auto metadata_entries =
            std::ranges::count(root->get(), detail::metadata_key, &json::object::member::key);
        if (metadata_entries > 1) {
            return std::unexpected(rei::error{
                formats::error_code::invalid_value,
                std::format("the header has {} {} entries", metadata_entries, detail::metadata_key),
            });
        }

        auto metadata = std::map<std::string, std::string, std::less<>>{};
        if (const auto found = root->get().find(detail::metadata_key); found && !found->get().is_null()) {
            const auto members = found->get().as_object();
            if (!members) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("{} is not an object", detail::metadata_key),
                });
            }

            for (auto position = 0uz; const auto [key, value] : members->get()) {
                const auto text = value.as_string();
                if (!text) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("metadata entry {} is not a string", position),
                    });
                }
                if (!metadata.try_emplace(std::string{key}, *text).second) {
                    const auto first = std::ranges::find(members->get(), key, &json::object::member::key);
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("metadata entry {} has the key of metadata entry {}", position,
                                    std::ranges::distance(members->get().begin(), first)),
                    });
                }

                position++;
            }
        }

        auto tensors = std::vector<header_tensor>{};
        for (const auto [key, value] : root->get()) {
            if (key == detail::metadata_key) {
                continue;
            }

            const auto position = tensors.size();
            const auto fields = value.as_object();
            if (!fields) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} is not an object", position),
                });
            }

            for (const std::string_view field : {"dtype", "shape", "data_offsets"}) {
                const auto count = std::ranges::count(fields->get(), field, &json::object::member::key);
                if (count != 1) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("tensor {} has {} {} fields instead of one", position, count, field),
                    });
                }
            }

            auto dtype = std::optional<ml::dtype>{};
            if (const auto spelling = fields->get().find("dtype")->get().as_string()) {
                for (auto index = 0uz; index < detail::spellings.size(); index++) {
                    if (detail::spellings[index] == *spelling) {
                        dtype = static_cast<ml::dtype>(index);
                    }
                }
            }
            if (!dtype) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} has a dtype the format does not define", position),
                });
            }

            const auto shape = fields->get().find("shape")->get().as_array();
            if (!shape) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} has a shape that is not an array", position),
                });
            }

            auto extents = std::vector<std::uint64_t>{};
            extents.reserve(shape->size());
            for (const auto& extent : *shape) {
                const auto natural = extent.as_unsigned();
                if (!natural) {
                    return std::unexpected(rei::error{
                        formats::error_code::invalid_value,
                        std::format("tensor {}: extent {} of its shape is not an unsigned integer", position,
                                    extents.size()),
                    });
                }

                extents.push_back(*natural);
            }

            const auto offsets = fields->get().find("data_offsets")->get().as_array();
            if (!offsets || offsets->size() != 2 || !offsets->front().as_unsigned() ||
                !offsets->back().as_unsigned()) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} has data_offsets that are not two unsigned integers", position),
                });
            }

            tensors.push_back({
                .name = key,
                .dtype = *dtype,
                .extents = std::move(extents),
                .begin = *offsets->front().as_unsigned(),
                .end = *offsets->back().as_unsigned(),
                .position = position,
            });
        }

        std::ranges::sort(tensors, {},
                          [](const header_tensor& tensor) -> std::tuple<std::string_view, std::size_t> {
                              return {tensor.name, tensor.position};
                          });
        if (const auto repeated = std::ranges::adjacent_find(tensors, {}, &header_tensor::name);
            repeated != tensors.end()) {
            return std::unexpected(rei::error{
                formats::error_code::invalid_value,
                std::format("tensor {} has the name of tensor {}", std::next(repeated)->position,
                            repeated->position),
            });
        }

        std::ranges::sort(
            tensors, {},
            [](const header_tensor& tensor) -> std::tuple<std::uint64_t, std::uint64_t, std::size_t> {
                return {tensor.begin, tensor.end, tensor.position};
            });

        auto end = std::uint64_t{};
        for (auto index = 0uz; index < tensors.size(); index++) {
            const auto& tensor = tensors[index];
            if (tensor.begin != end) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    index == 0 ? std::format("tensor {} starts at {} and the data at 0", tensor.position,
                                             tensor.begin)
                               : std::format("tensor {} starts at {} and tensor {} ends at {}",
                                             tensor.position, tensor.begin, tensors[index - 1].position, end),
                });
            }
            if (tensor.end < tensor.begin) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} ends at {}, before it starts at {}", tensor.position, tensor.end,
                                tensor.begin),
                });
            }

            const auto bits = detail::shape_bits(tensor.dtype, tensor.extents);
            if (!bits) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} has a shape whose bits do not fit 64 bits", tensor.position),
                });
            }
            if (*bits % 8 != 0) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {} takes {} bits, which is not a whole number of bytes",
                                tensor.position, *bits),
                });
            }
            if (tensor.end - tensor.begin != *bits / 8) {
                return std::unexpected(rei::error{
                    formats::error_code::invalid_value,
                    std::format("tensor {}: {} bytes do not hold its shape, which takes {}", tensor.position,
                                tensor.end - tensor.begin, *bits / 8),
                });
            }

            end = tensor.end;
        }

        if (end != payload.size()) {
            return std::unexpected(rei::error{
                formats::error_code::invalid_value,
                std::format("the tensors end at {} and the data at {}", end, payload.size()),
            });
        }

        auto entries = std::vector<ml::model::entry>{};
        entries.reserve(tensors.size());
        for (auto& tensor : tensors) {
            auto view =
                ml::tensor_view::make(tensor.dtype, ml::shape{std::move(tensor.extents)},
                                      payload.subspan(static_cast<std::size_t>(tensor.begin),
                                                      static_cast<std::size_t>(tensor.end - tensor.begin)));
            if (!view) {
                return std::unexpected(view.error());
            }

            entries.push_back({.name = std::string{tensor.name}, .tensor = *std::move(view)});
        }

        auto made = ml::model::make(std::move(entries));
        if (made) {
            made->metadata() = std::move(metadata);
        }

        return made;
    }

    auto open(const std::filesystem::path& file, const safetensors::parse_options& options)
        -> std::expected<ml::model, rei::error> {
        auto mapping = core::mapped_file::open(file);
        if (!mapping) {
            return std::unexpected(mapping.error());
        }

        auto model = safetensors::parse(mapping->bytes(), options);
        if (model) {
            model->keep(*std::move(mapping));
        }

        return model;
    }
} // namespace rei::formats::safetensors
