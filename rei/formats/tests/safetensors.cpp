#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::formats::tests {
    namespace {
        auto read(const std::filesystem::path& path) -> std::vector<std::byte> {
            auto file = std::ifstream{path, std::ios::binary};
            const auto text =
                std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
            return std::as_bytes(std::span{text}) | std::ranges::to<std::vector>();
        }
    } // namespace

    TEST(safetensors, parse_views_the_callers_bytes_and_open_keeps_its_mapping) {
        const auto* const fixture = std::getenv("SAFETENSORS_REFERENCE");
        ASSERT_NE(fixture, nullptr) << "SAFETENSORS_REFERENCE should name the fixture";

        const auto bytes = read(fixture);
        const auto parsed = safetensors::parse(bytes);
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_EQ(parsed->entries().size(), 22U);

        const auto inside = [&](std::span<const std::byte> part) -> bool {
            return std::less_equal<>{}(bytes.data(), part.data()) &&
                   std::less_equal<>{}(part.data() + part.size(), bytes.data() + bytes.size());
        };
        for (const auto& [name, tensor] : parsed->entries()) {
            EXPECT_TRUE(inside(tensor.bytes())) << name;
        }

        auto opened = safetensors::open(fixture);
        ASSERT_TRUE(opened) << opened.error();

        const auto moved = ml::model{*std::move(opened)};
        ASSERT_EQ(moved.entries().size(), parsed->entries().size());
        for (auto index = 0uz; index < moved.entries().size(); index++) {
            const auto& [name, tensor] = moved.entries()[index];
            EXPECT_EQ(name, parsed->entries()[index].name);
            EXPECT_TRUE(std::ranges::equal(tensor.bytes(), parsed->entries()[index].tensor.bytes())) << name;
        }

        const auto scalar = moved.find("scalar");
        ASSERT_TRUE(scalar);
        const auto values = scalar->get().values<float>();
        ASSERT_TRUE(values);
        EXPECT_EQ(values->size(), 1U);
        EXPECT_EQ(values->front(), 1.5F);
        EXPECT_EQ(moved.metadata(), (std::map<std::string, std::string, std::less<>>{{"format", "pt"}}));
    }

    TEST(safetensors, writes_every_dtype_and_reads_the_same_bytes_back) {
        auto model = ml::model{};
        for (auto index = 0uz; index <= std::to_underlying(ml::dtype::uint64); index++) {
            const auto dtype = static_cast<ml::dtype>(index);
            auto tensor = ml::tensor::make(dtype, ml::shape{2, 4});
            ASSERT_TRUE(tensor) << tensor.error();

            const auto bytes = tensor->bytes();
            for (auto offset = 0uz; offset < bytes.size(); offset++) {
                bytes[offset] = static_cast<std::byte>((index * 31) + (offset * 7) + 1);
            }

            const auto added = model.add(std::string{ml::to_string(dtype)}, *std::move(tensor));
            ASSERT_TRUE(added) << added.error();
        }

        const auto written = safetensors::serialize(model);
        ASSERT_TRUE(written) << written.error();

        const auto read_back = safetensors::parse(*written);
        ASSERT_TRUE(read_back) << read_back.error();
        ASSERT_EQ(read_back->entries().size(), 22U);
        for (const auto& [name, tensor] : model.entries()) {
            const auto found = read_back->find(name);
            ASSERT_TRUE(found) << name;
            EXPECT_EQ(found->get().dtype(), tensor.dtype()) << name;
            EXPECT_EQ(found->get().shape(), tensor.shape()) << name;
            EXPECT_TRUE(std::ranges::equal(found->get().bytes(), tensor.bytes())) << name;
        }

        const auto text = std::string_view{reinterpret_cast<const char*>(written->data()), written->size()};
        EXPECT_TRUE(text.contains(R"("float6_e2m3":{"dtype":"F6_E2M3",)"));
        EXPECT_TRUE(text.contains(R"("float6_e3m2":{"dtype":"F6_E3M2",)"));

        const auto* const temporary = std::getenv("TEST_TMPDIR");
        ASSERT_NE(temporary, nullptr) << "TEST_TMPDIR should be set by Bazel";

        const auto file = std::filesystem::path{temporary} / "every_dtype.safetensors";
        const auto saved = safetensors::save(file, model);
        ASSERT_TRUE(saved) << saved.error();
        EXPECT_EQ(read(file), *written);
        EXPECT_FALSE(std::filesystem::exists(file.string() + ".partial"));
    }

    TEST(safetensors, reads_the_python_librarys_file_and_writes_it_back_byte_for_byte) {
        const auto* const fixture = std::getenv("SAFETENSORS_REFERENCE");
        ASSERT_NE(fixture, nullptr) << "SAFETENSORS_REFERENCE should name the fixture";

        const auto opened = safetensors::open(fixture);
        ASSERT_TRUE(opened) << opened.error();

        const auto written = safetensors::serialize(*opened);
        ASSERT_TRUE(written) << written.error();
        EXPECT_EQ(*written, read(fixture));
    }

    TEST(safetensors, keeps_metadata_scalars_and_zero_sized_tensors) {
        auto model = ml::model{};
        model.metadata() = {{"format", "pt"}, {"note", "a \"quoted\"\nline\x1f\\"}, {"empty", ""}};

        auto scalar = ml::tensor::make(ml::dtype::float64, ml::shape{});
        ASSERT_TRUE(scalar) << scalar.error();
        (*scalar->values<double>())[0] = 2.5;
        ASSERT_TRUE(model.add("scalar", *std::move(scalar)));

        for (const auto& [name, dtype, shape] : {
                 std::tuple{"rows", ml::dtype::float32, ml::shape{0, 4}},
                 std::tuple{"columns", ml::dtype::uint8, ml::shape{3, 0}},
                 std::tuple{"halves", ml::dtype::float16, ml::shape{0}},
             }) {
            auto empty = ml::tensor::make(dtype, shape);
            ASSERT_TRUE(empty) << empty.error();
            ASSERT_TRUE(model.add(name, *std::move(empty)));
        }

        const auto written = safetensors::serialize(model);
        ASSERT_TRUE(written) << written.error();

        const auto text = std::string_view{reinterpret_cast<const char*>(written->data()), written->size()};
        EXPECT_TRUE(text.contains(R"("note":"a \"quoted\"\nline\u001f\\")"));

        const auto read_back = safetensors::parse(*written);
        ASSERT_TRUE(read_back) << read_back.error();
        EXPECT_EQ(read_back->metadata(), model.metadata());

        const auto read_scalar = read_back->find("scalar");
        ASSERT_TRUE(read_scalar);
        EXPECT_TRUE(read_scalar->get().shape().extents().empty());
        const auto copied = ml::tensor{read_scalar->get()};
        const auto value = copied.values<double>();
        ASSERT_TRUE(value);
        EXPECT_EQ(value->front(), 2.5);

        for (const auto& [name, original] : model.entries()) {
            const auto found = read_back->find(name);
            ASSERT_TRUE(found) << name;
            EXPECT_EQ(found->get().dtype(), original.dtype()) << name;
            EXPECT_EQ(found->get().shape(), original.shape()) << name;
            EXPECT_EQ(found->get().bytes().size(), original.bytes().size()) << name;
        }

        const auto nothing = safetensors::serialize(ml::model{});
        ASSERT_TRUE(nothing) << nothing.error();

        auto expected = std::vector<std::byte>{std::byte{8}};
        expected.resize(8);
        expected.append_range(std::as_bytes(std::span{std::string_view{"{}      "}}));
        EXPECT_EQ(*nothing, expected);

        const auto read_nothing = safetensors::parse(*nothing);
        ASSERT_TRUE(read_nothing) << read_nothing.error();
        EXPECT_TRUE(read_nothing->entries().empty());
        EXPECT_TRUE(read_nothing->metadata().empty());
    }

    TEST(safetensors, refuses_what_the_format_cannot_hold_and_never_damages_a_file) {
        const auto* const temporary = std::getenv("TEST_TMPDIR");
        ASSERT_NE(temporary, nullptr) << "TEST_TMPDIR should be set by Bazel";

        const auto byte = ml::tensor::make(ml::dtype::uint8, ml::shape{1});
        ASSERT_TRUE(byte) << byte.error();
        auto overflowing = ml::tensor::make(ml::dtype::float32, ml::shape{0, 4611686018427387904});
        ASSERT_TRUE(overflowing) << overflowing.error();

        auto reserved = ml::model{};
        ASSERT_TRUE(reserved.add("__metadata__", byte->view()));
        auto unreadable = ml::model{};
        ASSERT_TRUE(unreadable.add("\xFF", byte->view()));
        auto annotated = ml::model{};
        annotated.metadata() = {{"note", "\xC0\xAF"}};
        auto huge = ml::model{};
        ASSERT_TRUE(huge.add("huge", *std::move(overflowing)));

        const auto file = std::filesystem::path{temporary} / "refused.safetensors";
        for (const auto& [model, detail] : {
                 std::pair{std::cref(reserved),
                           "entry 0 of the model has the name the format keeps for its metadata"},
                 std::pair{std::cref(unreadable), "entry 0 of the model has a name that is not UTF-8"},
                 std::pair{std::cref(annotated), "metadata entry 0 is not UTF-8"},
                 std::pair{std::cref(huge), "entry 0 of the model has a shape whose bits do not fit 64 bits"},
             }) {
            const auto written = safetensors::serialize(model);
            ASSERT_FALSE(written) << detail;
            EXPECT_EQ(written.error().code(), formats::error_code::invalid_value) << detail;
            EXPECT_EQ(written.error().detail(), detail);

            const auto saved = safetensors::save(file, model);
            ASSERT_FALSE(saved) << detail;
            EXPECT_EQ(saved.error().detail(), detail);
            EXPECT_FALSE(std::filesystem::exists(file)) << detail;
            EXPECT_FALSE(std::filesystem::exists(file.string() + ".partial")) << detail;
        }

        auto wordy = ml::model{};
        ASSERT_TRUE(wordy.add(std::string(100'000'000, 'n'), byte->view()));
        const auto oversized = safetensors::serialize(wordy);
        ASSERT_FALSE(oversized);
        EXPECT_EQ(oversized.error().code(), formats::error_code::size_exceeded);
        EXPECT_EQ(oversized.error().detail(), "the header is 100000056 bytes and the limit is 100000000");

        auto valid = ml::model{};
        ASSERT_TRUE(valid.add("byte", byte->view()));

        const auto directory = std::filesystem::path{temporary} / "taken.safetensors";
        auto ignored = std::error_code{};
        std::filesystem::create_directory(directory, ignored);
        ASSERT_TRUE(std::filesystem::is_directory(directory));

        const auto taken = safetensors::save(directory, valid);
        ASSERT_FALSE(taken);
        EXPECT_EQ(taken.error().detail(), "failed to write " + directory.string());
        EXPECT_FALSE(std::filesystem::exists(directory.string() + ".partial"));

#if !defined(_WIN32)
        const auto replaced = std::filesystem::path{temporary} / "replaced.safetensors";
        const auto first = safetensors::save(replaced, valid);
        ASSERT_TRUE(first) << first.error();
        const auto opened = safetensors::open(replaced);
        ASSERT_TRUE(opened) << opened.error();

        auto seven = ml::tensor::make(ml::dtype::uint8, ml::shape{1});
        ASSERT_TRUE(seven) << seven.error();
        seven->bytes()[0] = std::byte{7};
        auto other = ml::model{};
        ASSERT_TRUE(other.add("byte", *std::move(seven)));

        const auto second = safetensors::save(replaced, other);
        ASSERT_TRUE(second) << second.error();
        EXPECT_EQ(opened->find("byte")->get().bytes()[0], std::byte{0});
        EXPECT_EQ(read(replaced), *safetensors::serialize(other));
#endif
    }
} // namespace rei::formats::tests
