#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/mapped_file.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    TEST(ml_model, finds_tensors_by_name_and_groups_them_by_prefix) {
        const auto bytes = std::array<std::byte, 16>{};
        const auto names = std::array<std::string_view, 9>{
            "encoder.layer.1.weight",  "decoder.bias", "encoder.layer.0.weight",
            "encoder.layer.10.weight", "encoder",      "",
            "encoder.layer.0.bias",    "\xC3\xA9",     "z",
        };

        auto entries = std::vector<ml::model::entry>{};
        for (auto i = 0uz; i < names.size(); i++) {
            const auto view =
                ml::tensor_view::make(ml::dtype::uint8, ml::shape{i}, std::span{bytes}.first(i));
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            entries.push_back({.name = std::string{names[i]}, .tensor = *view});
        }
        auto model = ml::model::make(std::move(entries));
        ASSERT_TRUE(model.has_value()) << model.error().detail();

        const auto order = std::array<std::string_view, 9>{
            "",
            "decoder.bias",
            "encoder",
            "encoder.layer.0.bias",
            "encoder.layer.0.weight",
            "encoder.layer.1.weight",
            "encoder.layer.10.weight",
            "z",
            "\xC3\xA9",
        };
        EXPECT_TRUE(std::ranges::equal(model->entries(), order, {}, &ml::model::entry::name));

        for (auto i = 0uz; i < names.size(); i++) {
            const auto found = model->find(names[i]);
            ASSERT_TRUE(found.has_value()) << names[i];
            EXPECT_EQ(found->get().shape(), ml::shape{i}) << names[i];
        }
        EXPECT_FALSE(model->find("encoder.layer").has_value());
        EXPECT_FALSE(model->find("zz").has_value());

        const auto sorted = std::span{order};
        EXPECT_TRUE(std::ranges::equal(model->group("encoder.layer."), sorted.subspan(3, 4), {},
                                       &ml::model::entry::name));
        EXPECT_TRUE(std::ranges::equal(model->group("encoder.layer.1"), sorted.subspan(5, 2), {},
                                       &ml::model::entry::name));
        EXPECT_TRUE(
            std::ranges::equal(model->group("encoder"), sorted.subspan(2, 5), {}, &ml::model::entry::name));
        EXPECT_TRUE(
            std::ranges::equal(model->group("\xC3"), sorted.subspan(8, 1), {}, &ml::model::entry::name));
        EXPECT_EQ(model->group("").size(), order.size());
        EXPECT_TRUE(model->group("y").empty());
        EXPECT_TRUE(model->group("encoder.layer.2").empty());

        const auto added = ml::tensor_view::make(ml::dtype::uint8, ml::shape{9}, std::span{bytes}.first(9));
        ASSERT_TRUE(added.has_value()) << added.error().detail();
        ASSERT_TRUE(model->add("encoder.layer.2.weight", *added).has_value());
        EXPECT_TRUE(std::ranges::is_sorted(model->entries(), {}, &ml::model::entry::name));
        ASSERT_EQ(model->group("encoder.layer.").size(), 5U);
        EXPECT_EQ(model->group("encoder.layer.")[4].name, "encoder.layer.2.weight");
        EXPECT_EQ(model->find("encoder.layer.2.weight")->get().shape(), ml::shape{9});
    }

    TEST(ml_model, refuses_a_second_tensor_of_a_name) {
        const auto bytes = std::array<std::byte, 8>{};
        const auto small = ml::tensor_view::make(ml::dtype::uint8, ml::shape{2}, std::span{bytes}.first(2));
        const auto large = ml::tensor_view::make(ml::dtype::uint8, ml::shape{8}, std::span{bytes});
        ASSERT_TRUE(small.has_value() && large.has_value());

        const auto made = ml::model::make({
            {.name = "a", .tensor = *small},
            {.name = "b", .tensor = *small},
            {.name = "a", .tensor = *large},
        });
        ASSERT_FALSE(made.has_value());
        EXPECT_EQ(made.error().code(), ml::error_code::duplicate_name);

        auto model = ml::model{};
        ASSERT_TRUE(model.add("a", *small).has_value());

        const auto viewed = model.add("a", *large);
        ASSERT_FALSE(viewed.has_value());
        EXPECT_EQ(viewed.error().code(), ml::error_code::duplicate_name);

        auto owned = ml::tensor::make(ml::dtype::uint8, ml::shape{4});
        ASSERT_TRUE(owned.has_value()) << owned.error().detail();
        const auto moved_in = model.add("a", std::move(*owned));
        ASSERT_FALSE(moved_in.has_value());
        EXPECT_EQ(moved_in.error().code(), ml::error_code::duplicate_name);

        ASSERT_EQ(model.entries().size(), 1U);
        EXPECT_EQ(model.find("a")->get().shape(), ml::shape{2});
        EXPECT_EQ(model.find("a")->get().bytes().data(), bytes.data());

        auto other = ml::tensor::make(ml::dtype::uint8, ml::shape{4});
        ASSERT_TRUE(other.has_value()) << other.error().detail();
        EXPECT_TRUE(model.add("b", std::move(*other)).has_value());
        EXPECT_EQ(model.entries().size(), 2U);
    }

    TEST(ml_model, totals_count_tensors_parameters_and_bytes) {
        struct shaped {
            std::string_view name;
            ml::dtype dtype;
            ml::shape shape;
        };

        const auto bytes = std::array<std::byte, 32>{};
        const auto tensors = std::array{
            shaped{.name = "encoder.weight", .dtype = ml::dtype::float32, .shape = ml::shape{2, 3}},
            shaped{.name = "encoder.bias", .dtype = ml::dtype::float16, .shape = ml::shape{4}},
            shaped{.name = "decoder.packed", .dtype = ml::dtype::float4, .shape = ml::shape{3, 2}},
            shaped{.name = "decoder.scale", .dtype = ml::dtype::int64, .shape = ml::shape{}},
            shaped{.name = "decoder.empty", .dtype = ml::dtype::float32, .shape = ml::shape{0, 5}},
        };

        auto model = ml::model{};
        for (const auto& [name, dtype, shape] : tensors) {
            const auto size = *shape.elements() * ml::bits(dtype) / 8;
            const auto view = ml::tensor_view::make(dtype, shape, std::span{bytes}.first(size));
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            ASSERT_TRUE(model.add(std::string{name}, *view).has_value());
        }

        const auto all = ml::total(model.entries());
        EXPECT_EQ(all.tensors, 5U);
        EXPECT_EQ(all.parameters, 17U);
        EXPECT_EQ(all.bytes, 43U);

        const auto encoder = ml::total(model.group("encoder."));
        EXPECT_EQ(encoder.tensors, 2U);
        EXPECT_EQ(encoder.parameters, 10U);
        EXPECT_EQ(encoder.bytes, 32U);

        const auto decoder = ml::total(model.group("decoder."));
        EXPECT_EQ(decoder.tensors, 3U);
        EXPECT_EQ(decoder.parameters, 7U);
        EXPECT_EQ(decoder.bytes, 11U);

        const auto nothing = ml::total({});
        EXPECT_EQ(nothing.tensors, 0U);
        EXPECT_EQ(nothing.parameters, 0U);
        EXPECT_EQ(nothing.bytes, 0U);
    }

    TEST(ml_model, owned_tensors_and_metadata_survive_a_move) {
        constexpr auto owned_count = 200uz;

        auto model = ml::model{};
        for (auto i = 0uz; i < owned_count; i++) {
            auto tensor = ml::tensor::make(ml::dtype::uint32, ml::shape{3});
            ASSERT_TRUE(tensor.has_value()) << tensor.error().detail();
            std::ranges::fill(*tensor->values<std::uint32_t>(), static_cast<std::uint32_t>(i));
            ASSERT_TRUE(model.add(std::format("owned.{:03}", i), std::move(*tensor)).has_value());
        }
        model.metadata()["format"] = "pt";

        auto contents = std::array<std::vector<std::byte>, 2>{};
        for (auto i = 0uz; i < contents.size(); i++) {
            contents[i] = std::vector<std::byte>(100 + i, static_cast<std::byte>(i + 1));
            const auto file =
                std::filesystem::path{::testing::TempDir()} / std::format("ml_model_mapped_{}.bin", i);
            {
                auto output = std::ofstream{file, std::ios::binary | std::ios::trunc};
                output.write(reinterpret_cast<const char*>(contents[i].data()),
                             static_cast<std::streamsize>(contents[i].size()));
            }

            auto mapping = core::mapped_file::open(file);
            ASSERT_TRUE(mapping.has_value()) << mapping.error().detail();
            const auto view =
                ml::tensor_view::make(ml::dtype::uint8, ml::shape{contents[i].size()}, mapping->bytes());
            ASSERT_TRUE(view.has_value()) << view.error().detail();
            ASSERT_TRUE(model.add(std::format("mapped.{}", i), *view).has_value());
            model.keep(std::move(*mapping));
        }

        const auto holds_everything = [&contents](const ml::model& held) -> void {
            for (auto i = 0uz; i < owned_count; i++) {
                const auto found = held.find(std::format("owned.{:03}", i));
                ASSERT_TRUE(found.has_value()) << i;
                const auto values = found->get().values<std::uint32_t>();
                ASSERT_TRUE(values.has_value()) << i;
                EXPECT_TRUE(std::ranges::all_of(*values, [i](std::uint32_t value) -> bool {
                    return value == i;
                })) << i;
            }
            for (auto i = 0uz; i < contents.size(); i++) {
                const auto found = held.find(std::format("mapped.{}", i));
                ASSERT_TRUE(found.has_value()) << i;
                EXPECT_TRUE(std::ranges::equal(found->get().bytes(), contents[i])) << i;
            }
            EXPECT_EQ(held.metadata(), (std::map<std::string, std::string, std::less<>>{{"format", "pt"}}));
        };

        holds_everything(model);

        auto moved = std::move(model);
        holds_everything(moved);

        auto assigned = ml::model{};
        assigned = std::move(moved);
        holds_everything(assigned);
        EXPECT_EQ(ml::total(assigned.group("owned.")).tensors, owned_count);
    }
} // namespace rei::ml::tests
