#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/mp3_detail.hpp"

namespace rei::media {
    namespace {
        namespace layer3 = detail::layer3;

        constexpr auto table_1 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b001, .length = 3},
            {.code = 0b01, .length = 2},
            {.code = 0b000, .length = 3},
        });

        constexpr auto table_2 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b010, .length = 3},
            {.code = 0b000001, .length = 6},
            {.code = 0b011, .length = 3},
            {.code = 0b001, .length = 3},
            {.code = 0b00001, .length = 5},
            {.code = 0b00011, .length = 5},
            {.code = 0b00010, .length = 5},
            {.code = 0b000000, .length = 6},
        });

        constexpr auto table_3 = std::to_array<layer3::huffman_code>({
            {.code = 0b11, .length = 2},
            {.code = 0b10, .length = 2},
            {.code = 0b000001, .length = 6},
            {.code = 0b001, .length = 3},
            {.code = 0b01, .length = 2},
            {.code = 0b00001, .length = 5},
            {.code = 0b00011, .length = 5},
            {.code = 0b00010, .length = 5},
            {.code = 0b000000, .length = 6},
        });

        constexpr auto table_5 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b010, .length = 3},
            {.code = 0b000110, .length = 6},
            {.code = 0b0000101, .length = 7},
            {.code = 0b011, .length = 3},
            {.code = 0b001, .length = 3},
            {.code = 0b000100, .length = 6},
            {.code = 0b0000100, .length = 7},
            {.code = 0b000111, .length = 6},
            {.code = 0b000101, .length = 6},
            {.code = 0b0000111, .length = 7},
            {.code = 0b00000001, .length = 8},
            {.code = 0b0000110, .length = 7},
            {.code = 0b000001, .length = 6},
            {.code = 0b0000001, .length = 7},
            {.code = 0b00000000, .length = 8},
        });

        constexpr auto table_6 = std::to_array<layer3::huffman_code>({
            {.code = 0b111, .length = 3},
            {.code = 0b011, .length = 3},
            {.code = 0b00101, .length = 5},
            {.code = 0b0000001, .length = 7},
            {.code = 0b110, .length = 3},
            {.code = 0b10, .length = 2},
            {.code = 0b0011, .length = 4},
            {.code = 0b00010, .length = 5},
            {.code = 0b0101, .length = 4},
            {.code = 0b0100, .length = 4},
            {.code = 0b00100, .length = 5},
            {.code = 0b000001, .length = 6},
            {.code = 0b000011, .length = 6},
            {.code = 0b00011, .length = 5},
            {.code = 0b000010, .length = 6},
            {.code = 0b0000000, .length = 7},
        });

        constexpr auto table_7 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},           {.code = 0b010, .length = 3},
            {.code = 0b001010, .length = 6},      {.code = 0b00010011, .length = 8},
            {.code = 0b00010000, .length = 8},    {.code = 0b000001010, .length = 9},
            {.code = 0b011, .length = 3},         {.code = 0b0011, .length = 4},
            {.code = 0b000111, .length = 6},      {.code = 0b0001010, .length = 7},
            {.code = 0b0000101, .length = 7},     {.code = 0b00000011, .length = 8},
            {.code = 0b001011, .length = 6},      {.code = 0b00100, .length = 5},
            {.code = 0b0001101, .length = 7},     {.code = 0b00010001, .length = 8},
            {.code = 0b00001000, .length = 8},    {.code = 0b000000100, .length = 9},
            {.code = 0b0001100, .length = 7},     {.code = 0b0001011, .length = 7},
            {.code = 0b00010010, .length = 8},    {.code = 0b000001111, .length = 9},
            {.code = 0b000001011, .length = 9},   {.code = 0b000000010, .length = 9},
            {.code = 0b0000111, .length = 7},     {.code = 0b0000110, .length = 7},
            {.code = 0b00001001, .length = 8},    {.code = 0b000001110, .length = 9},
            {.code = 0b000000011, .length = 9},   {.code = 0b0000000001, .length = 10},
            {.code = 0b00000110, .length = 8},    {.code = 0b00000100, .length = 8},
            {.code = 0b000000101, .length = 9},   {.code = 0b0000000011, .length = 10},
            {.code = 0b0000000010, .length = 10}, {.code = 0b0000000000, .length = 10},
        });

        constexpr auto table_8 = std::to_array<layer3::huffman_code>({
            {.code = 0b11, .length = 2},           {.code = 0b100, .length = 3},
            {.code = 0b000110, .length = 6},       {.code = 0b00010010, .length = 8},
            {.code = 0b00001100, .length = 8},     {.code = 0b000000101, .length = 9},
            {.code = 0b101, .length = 3},          {.code = 0b01, .length = 2},
            {.code = 0b0010, .length = 4},         {.code = 0b00010000, .length = 8},
            {.code = 0b00001001, .length = 8},     {.code = 0b00000011, .length = 8},
            {.code = 0b000111, .length = 6},       {.code = 0b0011, .length = 4},
            {.code = 0b000101, .length = 6},       {.code = 0b00001110, .length = 8},
            {.code = 0b00000111, .length = 8},     {.code = 0b000000011, .length = 9},
            {.code = 0b00010011, .length = 8},     {.code = 0b00010001, .length = 8},
            {.code = 0b00001111, .length = 8},     {.code = 0b000001101, .length = 9},
            {.code = 0b000001010, .length = 9},    {.code = 0b0000000100, .length = 10},
            {.code = 0b00001101, .length = 8},     {.code = 0b0000101, .length = 7},
            {.code = 0b00001000, .length = 8},     {.code = 0b000001011, .length = 9},
            {.code = 0b0000000101, .length = 10},  {.code = 0b0000000001, .length = 10},
            {.code = 0b000001100, .length = 9},    {.code = 0b00000100, .length = 8},
            {.code = 0b000000100, .length = 9},    {.code = 0b000000001, .length = 9},
            {.code = 0b00000000001, .length = 11}, {.code = 0b00000000000, .length = 11},
        });

        constexpr auto table_9 = std::to_array<layer3::huffman_code>({
            {.code = 0b111, .length = 3},       {.code = 0b101, .length = 3},
            {.code = 0b01001, .length = 5},     {.code = 0b001110, .length = 6},
            {.code = 0b00001111, .length = 8},  {.code = 0b000000111, .length = 9},
            {.code = 0b110, .length = 3},       {.code = 0b100, .length = 3},
            {.code = 0b0101, .length = 4},      {.code = 0b00101, .length = 5},
            {.code = 0b000110, .length = 6},    {.code = 0b00000111, .length = 8},
            {.code = 0b0111, .length = 4},      {.code = 0b0110, .length = 4},
            {.code = 0b01000, .length = 5},     {.code = 0b001000, .length = 6},
            {.code = 0b0001000, .length = 7},   {.code = 0b00000101, .length = 8},
            {.code = 0b001111, .length = 6},    {.code = 0b00110, .length = 5},
            {.code = 0b001001, .length = 6},    {.code = 0b0001010, .length = 7},
            {.code = 0b0000101, .length = 7},   {.code = 0b00000001, .length = 8},
            {.code = 0b0001011, .length = 7},   {.code = 0b000111, .length = 6},
            {.code = 0b0001001, .length = 7},   {.code = 0b0000110, .length = 7},
            {.code = 0b00000100, .length = 8},  {.code = 0b000000001, .length = 9},
            {.code = 0b00001110, .length = 8},  {.code = 0b0000100, .length = 7},
            {.code = 0b00000110, .length = 8},  {.code = 0b00000010, .length = 8},
            {.code = 0b000000110, .length = 9}, {.code = 0b000000000, .length = 9},
        });

        constexpr auto table_10 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b010, .length = 3},
            {.code = 0b001010, .length = 6},
            {.code = 0b00010111, .length = 8},
            {.code = 0b000100011, .length = 9},
            {.code = 0b000011110, .length = 9},
            {.code = 0b000001100, .length = 9},
            {.code = 0b0000010001, .length = 10},
            {.code = 0b011, .length = 3},
            {.code = 0b0011, .length = 4},
            {.code = 0b001000, .length = 6},
            {.code = 0b0001100, .length = 7},
            {.code = 0b00010010, .length = 8},
            {.code = 0b000010101, .length = 9},
            {.code = 0b00001100, .length = 8},
            {.code = 0b00000111, .length = 8},
            {.code = 0b001011, .length = 6},
            {.code = 0b001001, .length = 6},
            {.code = 0b0001111, .length = 7},
            {.code = 0b00010101, .length = 8},
            {.code = 0b000100000, .length = 9},
            {.code = 0b0000101000, .length = 10},
            {.code = 0b000010011, .length = 9},
            {.code = 0b000000110, .length = 9},
            {.code = 0b0001110, .length = 7},
            {.code = 0b0001101, .length = 7},
            {.code = 0b00010110, .length = 8},
            {.code = 0b000100010, .length = 9},
            {.code = 0b0000101110, .length = 10},
            {.code = 0b0000010111, .length = 10},
            {.code = 0b000010010, .length = 9},
            {.code = 0b0000000111, .length = 10},
            {.code = 0b00010100, .length = 8},
            {.code = 0b00010011, .length = 8},
            {.code = 0b000100001, .length = 9},
            {.code = 0b0000101111, .length = 10},
            {.code = 0b0000011011, .length = 10},
            {.code = 0b0000010110, .length = 10},
            {.code = 0b0000001001, .length = 10},
            {.code = 0b0000000011, .length = 10},
            {.code = 0b000011111, .length = 9},
            {.code = 0b000010110, .length = 9},
            {.code = 0b0000101001, .length = 10},
            {.code = 0b0000011010, .length = 10},
            {.code = 0b00000010101, .length = 11},
            {.code = 0b00000010100, .length = 11},
            {.code = 0b0000000101, .length = 10},
            {.code = 0b00000000011, .length = 11},
            {.code = 0b00001110, .length = 8},
            {.code = 0b00001101, .length = 8},
            {.code = 0b000001010, .length = 9},
            {.code = 0b0000001011, .length = 10},
            {.code = 0b0000010000, .length = 10},
            {.code = 0b0000000110, .length = 10},
            {.code = 0b00000000101, .length = 11},
            {.code = 0b00000000001, .length = 11},
            {.code = 0b000001001, .length = 9},
            {.code = 0b00001000, .length = 8},
            {.code = 0b000000111, .length = 9},
            {.code = 0b0000001000, .length = 10},
            {.code = 0b0000000100, .length = 10},
            {.code = 0b00000000100, .length = 11},
            {.code = 0b00000000010, .length = 11},
            {.code = 0b00000000000, .length = 11},
        });

        constexpr auto table_11 = std::to_array<layer3::huffman_code>({
            {.code = 0b11, .length = 2},          {.code = 0b100, .length = 3},
            {.code = 0b01010, .length = 5},       {.code = 0b0011000, .length = 7},
            {.code = 0b00100010, .length = 8},    {.code = 0b000100001, .length = 9},
            {.code = 0b00010101, .length = 8},    {.code = 0b000001111, .length = 9},
            {.code = 0b101, .length = 3},         {.code = 0b011, .length = 3},
            {.code = 0b0100, .length = 4},        {.code = 0b001010, .length = 6},
            {.code = 0b00100000, .length = 8},    {.code = 0b00010001, .length = 8},
            {.code = 0b0001011, .length = 7},     {.code = 0b00001010, .length = 8},
            {.code = 0b01011, .length = 5},       {.code = 0b00111, .length = 5},
            {.code = 0b001101, .length = 6},      {.code = 0b0010010, .length = 7},
            {.code = 0b00011110, .length = 8},    {.code = 0b000011111, .length = 9},
            {.code = 0b00010100, .length = 8},    {.code = 0b00000101, .length = 8},
            {.code = 0b0011001, .length = 7},     {.code = 0b001011, .length = 6},
            {.code = 0b0010011, .length = 7},     {.code = 0b000111011, .length = 9},
            {.code = 0b00011011, .length = 8},    {.code = 0b0000010010, .length = 10},
            {.code = 0b00001100, .length = 8},    {.code = 0b000000101, .length = 9},
            {.code = 0b00100011, .length = 8},    {.code = 0b00100001, .length = 8},
            {.code = 0b00011111, .length = 8},    {.code = 0b000111010, .length = 9},
            {.code = 0b000011110, .length = 9},   {.code = 0b0000010000, .length = 10},
            {.code = 0b000000111, .length = 9},   {.code = 0b0000000101, .length = 10},
            {.code = 0b00011100, .length = 8},    {.code = 0b00011010, .length = 8},
            {.code = 0b000100000, .length = 9},   {.code = 0b0000010011, .length = 10},
            {.code = 0b0000010001, .length = 10}, {.code = 0b00000001111, .length = 11},
            {.code = 0b0000001000, .length = 10}, {.code = 0b00000001110, .length = 11},
            {.code = 0b00001110, .length = 8},    {.code = 0b0001100, .length = 7},
            {.code = 0b0001001, .length = 7},     {.code = 0b00001101, .length = 8},
            {.code = 0b000001110, .length = 9},   {.code = 0b0000001001, .length = 10},
            {.code = 0b0000000100, .length = 10}, {.code = 0b0000000001, .length = 10},
            {.code = 0b00001011, .length = 8},    {.code = 0b0000100, .length = 7},
            {.code = 0b00000110, .length = 8},    {.code = 0b000000110, .length = 9},
            {.code = 0b0000000110, .length = 10}, {.code = 0b0000000011, .length = 10},
            {.code = 0b0000000010, .length = 10}, {.code = 0b0000000000, .length = 10},
        });

        constexpr auto table_12 = std::to_array<layer3::huffman_code>({
            {.code = 0b1001, .length = 4},      {.code = 0b110, .length = 3},
            {.code = 0b10000, .length = 5},     {.code = 0b0100001, .length = 7},
            {.code = 0b00101001, .length = 8},  {.code = 0b000100111, .length = 9},
            {.code = 0b000100110, .length = 9}, {.code = 0b000011010, .length = 9},
            {.code = 0b111, .length = 3},       {.code = 0b101, .length = 3},
            {.code = 0b0110, .length = 4},      {.code = 0b01001, .length = 5},
            {.code = 0b0010111, .length = 7},   {.code = 0b0010000, .length = 7},
            {.code = 0b00011010, .length = 8},  {.code = 0b00001011, .length = 8},
            {.code = 0b10001, .length = 5},     {.code = 0b0111, .length = 4},
            {.code = 0b01011, .length = 5},     {.code = 0b001110, .length = 6},
            {.code = 0b0010101, .length = 7},   {.code = 0b00011110, .length = 8},
            {.code = 0b0001010, .length = 7},   {.code = 0b00000111, .length = 8},
            {.code = 0b010001, .length = 6},    {.code = 0b01010, .length = 5},
            {.code = 0b001111, .length = 6},    {.code = 0b001100, .length = 6},
            {.code = 0b0010010, .length = 7},   {.code = 0b00011100, .length = 8},
            {.code = 0b00001110, .length = 8},  {.code = 0b00000101, .length = 8},
            {.code = 0b0100000, .length = 7},   {.code = 0b001101, .length = 6},
            {.code = 0b0010110, .length = 7},   {.code = 0b0010011, .length = 7},
            {.code = 0b00010010, .length = 8},  {.code = 0b00010000, .length = 8},
            {.code = 0b00001001, .length = 8},  {.code = 0b000000101, .length = 9},
            {.code = 0b00101000, .length = 8},  {.code = 0b0010001, .length = 7},
            {.code = 0b00011111, .length = 8},  {.code = 0b00011101, .length = 8},
            {.code = 0b00010001, .length = 8},  {.code = 0b000001101, .length = 9},
            {.code = 0b00000100, .length = 8},  {.code = 0b000000010, .length = 9},
            {.code = 0b00011011, .length = 8},  {.code = 0b0001100, .length = 7},
            {.code = 0b0001011, .length = 7},   {.code = 0b00001111, .length = 8},
            {.code = 0b00001010, .length = 8},  {.code = 0b000000111, .length = 9},
            {.code = 0b000000100, .length = 9}, {.code = 0b0000000001, .length = 10},
            {.code = 0b000011011, .length = 9}, {.code = 0b00001100, .length = 8},
            {.code = 0b00001000, .length = 8},  {.code = 0b000001100, .length = 9},
            {.code = 0b000000110, .length = 9}, {.code = 0b000000011, .length = 9},
            {.code = 0b000000001, .length = 9}, {.code = 0b0000000000, .length = 10},
        });

        constexpr auto table_13 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b0101, .length = 4},
            {.code = 0b001110, .length = 6},
            {.code = 0b0010101, .length = 7},
            {.code = 0b00100010, .length = 8},
            {.code = 0b000110011, .length = 9},
            {.code = 0b000101110, .length = 9},
            {.code = 0b0001000111, .length = 10},
            {.code = 0b000101010, .length = 9},
            {.code = 0b0000110100, .length = 10},
            {.code = 0b00001000100, .length = 11},
            {.code = 0b00000110100, .length = 11},
            {.code = 0b000001000011, .length = 12},
            {.code = 0b000000101100, .length = 12},
            {.code = 0b0000000101011, .length = 13},
            {.code = 0b0000000010011, .length = 13},
            {.code = 0b011, .length = 3},
            {.code = 0b0100, .length = 4},
            {.code = 0b001100, .length = 6},
            {.code = 0b0010011, .length = 7},
            {.code = 0b00011111, .length = 8},
            {.code = 0b00011010, .length = 8},
            {.code = 0b000101100, .length = 9},
            {.code = 0b000100001, .length = 9},
            {.code = 0b000011111, .length = 9},
            {.code = 0b000011000, .length = 9},
            {.code = 0b0000100000, .length = 10},
            {.code = 0b0000011000, .length = 10},
            {.code = 0b00000011111, .length = 11},
            {.code = 0b000000100011, .length = 12},
            {.code = 0b000000010110, .length = 12},
            {.code = 0b000000001110, .length = 12},
            {.code = 0b001111, .length = 6},
            {.code = 0b001101, .length = 6},
            {.code = 0b0010111, .length = 7},
            {.code = 0b00100100, .length = 8},
            {.code = 0b000111011, .length = 9},
            {.code = 0b000110001, .length = 9},
            {.code = 0b0001001101, .length = 10},
            {.code = 0b0001000001, .length = 10},
            {.code = 0b000011101, .length = 9},
            {.code = 0b0000101000, .length = 10},
            {.code = 0b0000011110, .length = 10},
            {.code = 0b00000101000, .length = 11},
            {.code = 0b00000011011, .length = 11},
            {.code = 0b000000100001, .length = 12},
            {.code = 0b0000000101010, .length = 13},
            {.code = 0b0000000010000, .length = 13},
            {.code = 0b0010110, .length = 7},
            {.code = 0b0010100, .length = 7},
            {.code = 0b00100101, .length = 8},
            {.code = 0b000111101, .length = 9},
            {.code = 0b000111000, .length = 9},
            {.code = 0b0001001111, .length = 10},
            {.code = 0b0001001001, .length = 10},
            {.code = 0b0001000000, .length = 10},
            {.code = 0b0000101011, .length = 10},
            {.code = 0b00001001100, .length = 11},
            {.code = 0b00000111000, .length = 11},
            {.code = 0b00000100101, .length = 11},
            {.code = 0b00000011010, .length = 11},
            {.code = 0b000000011111, .length = 12},
            {.code = 0b0000000011001, .length = 13},
            {.code = 0b0000000001110, .length = 13},
            {.code = 0b00100011, .length = 8},
            {.code = 0b0010000, .length = 7},
            {.code = 0b000111100, .length = 9},
            {.code = 0b000111001, .length = 9},
            {.code = 0b0001100001, .length = 10},
            {.code = 0b0001001011, .length = 10},
            {.code = 0b00001110010, .length = 11},
            {.code = 0b00001011011, .length = 11},
            {.code = 0b0000110110, .length = 10},
            {.code = 0b00001001001, .length = 11},
            {.code = 0b00000110111, .length = 11},
            {.code = 0b000000101001, .length = 12},
            {.code = 0b000000110000, .length = 12},
            {.code = 0b0000000110101, .length = 13},
            {.code = 0b0000000010111, .length = 13},
            {.code = 0b00000000011000, .length = 14},
            {.code = 0b000111010, .length = 9},
            {.code = 0b00011011, .length = 8},
            {.code = 0b000110010, .length = 9},
            {.code = 0b0001100000, .length = 10},
            {.code = 0b0001001100, .length = 10},
            {.code = 0b0001000110, .length = 10},
            {.code = 0b00001011101, .length = 11},
            {.code = 0b00001010100, .length = 11},
            {.code = 0b00001001101, .length = 11},
            {.code = 0b00000111010, .length = 11},
            {.code = 0b000001001111, .length = 12},
            {.code = 0b00000011101, .length = 11},
            {.code = 0b0000001001010, .length = 13},
            {.code = 0b0000000110001, .length = 13},
            {.code = 0b00000000101001, .length = 14},
            {.code = 0b00000000010001, .length = 14},
            {.code = 0b000101111, .length = 9},
            {.code = 0b000101101, .length = 9},
            {.code = 0b0001001110, .length = 10},
            {.code = 0b0001001010, .length = 10},
            {.code = 0b00001110011, .length = 11},
            {.code = 0b00001011110, .length = 11},
            {.code = 0b00001011010, .length = 11},
            {.code = 0b00001001111, .length = 11},
            {.code = 0b00001000101, .length = 11},
            {.code = 0b000001010011, .length = 12},
            {.code = 0b000001000111, .length = 12},
            {.code = 0b000000110010, .length = 12},
            {.code = 0b0000000111011, .length = 13},
            {.code = 0b0000000100110, .length = 13},
            {.code = 0b00000000100100, .length = 14},
            {.code = 0b00000000001111, .length = 14},
            {.code = 0b0001001000, .length = 10},
            {.code = 0b000100010, .length = 9},
            {.code = 0b0000111000, .length = 10},
            {.code = 0b00001011111, .length = 11},
            {.code = 0b00001011100, .length = 11},
            {.code = 0b00001010101, .length = 11},
            {.code = 0b000001011011, .length = 12},
            {.code = 0b000001011010, .length = 12},
            {.code = 0b000001010110, .length = 12},
            {.code = 0b000001001001, .length = 12},
            {.code = 0b0000001001101, .length = 13},
            {.code = 0b0000001000001, .length = 13},
            {.code = 0b0000000110011, .length = 13},
            {.code = 0b00000000101100, .length = 14},
            {.code = 0b0000000000101011, .length = 16},
            {.code = 0b0000000000101010, .length = 16},
            {.code = 0b000101011, .length = 9},
            {.code = 0b00010100, .length = 8},
            {.code = 0b000011110, .length = 9},
            {.code = 0b0000101100, .length = 10},
            {.code = 0b0000110111, .length = 10},
            {.code = 0b00001001110, .length = 11},
            {.code = 0b00001001000, .length = 11},
            {.code = 0b000001010111, .length = 12},
            {.code = 0b000001001110, .length = 12},
            {.code = 0b000000111101, .length = 12},
            {.code = 0b000000101110, .length = 12},
            {.code = 0b0000000110110, .length = 13},
            {.code = 0b0000000100101, .length = 13},
            {.code = 0b00000000011110, .length = 14},
            {.code = 0b000000000010100, .length = 15},
            {.code = 0b000000000010000, .length = 15},
            {.code = 0b0000110101, .length = 10},
            {.code = 0b000011001, .length = 9},
            {.code = 0b0000101001, .length = 10},
            {.code = 0b0000100101, .length = 10},
            {.code = 0b00000101100, .length = 11},
            {.code = 0b00000111011, .length = 11},
            {.code = 0b00000110110, .length = 11},
            {.code = 0b0000001010001, .length = 13},
            {.code = 0b000001000010, .length = 12},
            {.code = 0b0000001001100, .length = 13},
            {.code = 0b0000000111001, .length = 13},
            {.code = 0b00000000110110, .length = 14},
            {.code = 0b00000000100101, .length = 14},
            {.code = 0b00000000010010, .length = 14},
            {.code = 0b0000000000100111, .length = 16},
            {.code = 0b000000000001011, .length = 15},
            {.code = 0b0000100011, .length = 10},
            {.code = 0b0000100001, .length = 10},
            {.code = 0b0000011111, .length = 10},
            {.code = 0b00000111001, .length = 11},
            {.code = 0b00000101010, .length = 11},
            {.code = 0b000001010010, .length = 12},
            {.code = 0b000001001000, .length = 12},
            {.code = 0b0000001010000, .length = 13},
            {.code = 0b000000101111, .length = 12},
            {.code = 0b0000000111010, .length = 13},
            {.code = 0b00000000110111, .length = 14},
            {.code = 0b0000000010101, .length = 13},
            {.code = 0b00000000010110, .length = 14},
            {.code = 0b000000000011010, .length = 15},
            {.code = 0b0000000000100110, .length = 16},
            {.code = 0b00000000000010110, .length = 17},
            {.code = 0b00000110101, .length = 11},
            {.code = 0b0000011001, .length = 10},
            {.code = 0b0000010111, .length = 10},
            {.code = 0b00000100110, .length = 11},
            {.code = 0b000001000110, .length = 12},
            {.code = 0b000000111100, .length = 12},
            {.code = 0b000000110011, .length = 12},
            {.code = 0b000000100100, .length = 12},
            {.code = 0b0000000110111, .length = 13},
            {.code = 0b0000000011010, .length = 13},
            {.code = 0b0000000100010, .length = 13},
            {.code = 0b00000000010111, .length = 14},
            {.code = 0b000000000011011, .length = 15},
            {.code = 0b000000000001110, .length = 15},
            {.code = 0b000000000001001, .length = 15},
            {.code = 0b0000000000000111, .length = 16},
            {.code = 0b00000100010, .length = 11},
            {.code = 0b00000100000, .length = 11},
            {.code = 0b00000011100, .length = 11},
            {.code = 0b000000100111, .length = 12},
            {.code = 0b000000110001, .length = 12},
            {.code = 0b0000001001011, .length = 13},
            {.code = 0b000000011110, .length = 12},
            {.code = 0b0000000110100, .length = 13},
            {.code = 0b00000000110000, .length = 14},
            {.code = 0b00000000101000, .length = 14},
            {.code = 0b000000000110100, .length = 15},
            {.code = 0b000000000011100, .length = 15},
            {.code = 0b000000000010010, .length = 15},
            {.code = 0b0000000000010001, .length = 16},
            {.code = 0b0000000000001001, .length = 16},
            {.code = 0b0000000000000101, .length = 16},
            {.code = 0b000000101101, .length = 12},
            {.code = 0b00000010101, .length = 11},
            {.code = 0b000000100010, .length = 12},
            {.code = 0b0000001000000, .length = 13},
            {.code = 0b0000000111000, .length = 13},
            {.code = 0b0000000110010, .length = 13},
            {.code = 0b00000000110001, .length = 14},
            {.code = 0b00000000101101, .length = 14},
            {.code = 0b00000000011111, .length = 14},
            {.code = 0b00000000010011, .length = 14},
            {.code = 0b00000000001100, .length = 14},
            {.code = 0b000000000001111, .length = 15},
            {.code = 0b0000000000001010, .length = 16},
            {.code = 0b000000000000111, .length = 15},
            {.code = 0b0000000000000110, .length = 16},
            {.code = 0b0000000000000011, .length = 16},
            {.code = 0b0000000110000, .length = 13},
            {.code = 0b000000010111, .length = 12},
            {.code = 0b000000010100, .length = 12},
            {.code = 0b0000000100111, .length = 13},
            {.code = 0b0000000100100, .length = 13},
            {.code = 0b0000000100011, .length = 13},
            {.code = 0b000000000110101, .length = 15},
            {.code = 0b00000000010101, .length = 14},
            {.code = 0b00000000010000, .length = 14},
            {.code = 0b00000000000010111, .length = 17},
            {.code = 0b000000000001101, .length = 15},
            {.code = 0b000000000001010, .length = 15},
            {.code = 0b000000000000110, .length = 15},
            {.code = 0b00000000000000001, .length = 17},
            {.code = 0b0000000000000100, .length = 16},
            {.code = 0b0000000000000010, .length = 16},
            {.code = 0b000000010000, .length = 12},
            {.code = 0b000000001111, .length = 12},
            {.code = 0b0000000010001, .length = 13},
            {.code = 0b00000000011011, .length = 14},
            {.code = 0b00000000011001, .length = 14},
            {.code = 0b00000000010100, .length = 14},
            {.code = 0b000000000011101, .length = 15},
            {.code = 0b00000000001011, .length = 14},
            {.code = 0b000000000010001, .length = 15},
            {.code = 0b000000000001100, .length = 15},
            {.code = 0b0000000000010000, .length = 16},
            {.code = 0b0000000000001000, .length = 16},
            {.code = 0b0000000000000000001, .length = 19},
            {.code = 0b000000000000000001, .length = 18},
            {.code = 0b0000000000000000000, .length = 19},
            {.code = 0b0000000000000001, .length = 16},
        });

        constexpr auto table_15 = std::to_array<layer3::huffman_code>({
            {.code = 0b111, .length = 3},
            {.code = 0b1100, .length = 4},
            {.code = 0b10010, .length = 5},
            {.code = 0b0110101, .length = 7},
            {.code = 0b0101111, .length = 7},
            {.code = 0b01001100, .length = 8},
            {.code = 0b001111100, .length = 9},
            {.code = 0b001101100, .length = 9},
            {.code = 0b001011001, .length = 9},
            {.code = 0b0001111011, .length = 10},
            {.code = 0b0001101100, .length = 10},
            {.code = 0b00001110111, .length = 11},
            {.code = 0b00001101011, .length = 11},
            {.code = 0b00001010001, .length = 11},
            {.code = 0b000001111010, .length = 12},
            {.code = 0b0000000111111, .length = 13},
            {.code = 0b1101, .length = 4},
            {.code = 0b101, .length = 3},
            {.code = 0b10000, .length = 5},
            {.code = 0b011011, .length = 6},
            {.code = 0b0101110, .length = 7},
            {.code = 0b0100100, .length = 7},
            {.code = 0b00111101, .length = 8},
            {.code = 0b00110011, .length = 8},
            {.code = 0b00101010, .length = 8},
            {.code = 0b001000110, .length = 9},
            {.code = 0b000110100, .length = 9},
            {.code = 0b0001010011, .length = 10},
            {.code = 0b0001000001, .length = 10},
            {.code = 0b0000101001, .length = 10},
            {.code = 0b00000111011, .length = 11},
            {.code = 0b00000100100, .length = 11},
            {.code = 0b10011, .length = 5},
            {.code = 0b10001, .length = 5},
            {.code = 0b01111, .length = 5},
            {.code = 0b011000, .length = 6},
            {.code = 0b0101001, .length = 7},
            {.code = 0b0100010, .length = 7},
            {.code = 0b00111011, .length = 8},
            {.code = 0b00110000, .length = 8},
            {.code = 0b00101000, .length = 8},
            {.code = 0b001000000, .length = 9},
            {.code = 0b000110010, .length = 9},
            {.code = 0b0001001110, .length = 10},
            {.code = 0b0000111110, .length = 10},
            {.code = 0b00001010000, .length = 11},
            {.code = 0b00000111000, .length = 11},
            {.code = 0b00000100001, .length = 11},
            {.code = 0b011101, .length = 6},
            {.code = 0b011100, .length = 6},
            {.code = 0b011001, .length = 6},
            {.code = 0b0101011, .length = 7},
            {.code = 0b0100111, .length = 7},
            {.code = 0b00111111, .length = 8},
            {.code = 0b00110111, .length = 8},
            {.code = 0b001011101, .length = 9},
            {.code = 0b001001100, .length = 9},
            {.code = 0b000111011, .length = 9},
            {.code = 0b0001011101, .length = 10},
            {.code = 0b0001001000, .length = 10},
            {.code = 0b0000110110, .length = 10},
            {.code = 0b00001001011, .length = 11},
            {.code = 0b00000110010, .length = 11},
            {.code = 0b00000011101, .length = 11},
            {.code = 0b0110100, .length = 7},
            {.code = 0b010110, .length = 6},
            {.code = 0b0101010, .length = 7},
            {.code = 0b0101000, .length = 7},
            {.code = 0b01000011, .length = 8},
            {.code = 0b00111001, .length = 8},
            {.code = 0b001011111, .length = 9},
            {.code = 0b001001111, .length = 9},
            {.code = 0b001001000, .length = 9},
            {.code = 0b000111001, .length = 9},
            {.code = 0b0001011001, .length = 10},
            {.code = 0b0001000101, .length = 10},
            {.code = 0b0000110001, .length = 10},
            {.code = 0b00001000010, .length = 11},
            {.code = 0b00000101110, .length = 11},
            {.code = 0b00000011011, .length = 11},
            {.code = 0b01001101, .length = 8},
            {.code = 0b0100101, .length = 7},
            {.code = 0b0100011, .length = 7},
            {.code = 0b01000010, .length = 8},
            {.code = 0b00111010, .length = 8},
            {.code = 0b00110100, .length = 8},
            {.code = 0b001011011, .length = 9},
            {.code = 0b001001010, .length = 9},
            {.code = 0b000111110, .length = 9},
            {.code = 0b000110000, .length = 9},
            {.code = 0b0001001111, .length = 10},
            {.code = 0b0000111111, .length = 10},
            {.code = 0b00001011010, .length = 11},
            {.code = 0b00000111110, .length = 11},
            {.code = 0b00000101000, .length = 11},
            {.code = 0b000000100110, .length = 12},
            {.code = 0b001111101, .length = 9},
            {.code = 0b0100000, .length = 7},
            {.code = 0b00111100, .length = 8},
            {.code = 0b00111000, .length = 8},
            {.code = 0b00110010, .length = 8},
            {.code = 0b001011100, .length = 9},
            {.code = 0b001001110, .length = 9},
            {.code = 0b001000001, .length = 9},
            {.code = 0b000110111, .length = 9},
            {.code = 0b0001010111, .length = 10},
            {.code = 0b0001000111, .length = 10},
            {.code = 0b0000110011, .length = 10},
            {.code = 0b00001001001, .length = 11},
            {.code = 0b00000110011, .length = 11},
            {.code = 0b000001000110, .length = 12},
            {.code = 0b000000011110, .length = 12},
            {.code = 0b001101101, .length = 9},
            {.code = 0b00110101, .length = 8},
            {.code = 0b00110001, .length = 8},
            {.code = 0b001011110, .length = 9},
            {.code = 0b001011000, .length = 9},
            {.code = 0b001001011, .length = 9},
            {.code = 0b001000010, .length = 9},
            {.code = 0b0001111010, .length = 10},
            {.code = 0b0001011011, .length = 10},
            {.code = 0b0001001001, .length = 10},
            {.code = 0b0000111000, .length = 10},
            {.code = 0b0000101010, .length = 10},
            {.code = 0b00001000000, .length = 11},
            {.code = 0b00000101100, .length = 11},
            {.code = 0b00000010101, .length = 11},
            {.code = 0b000000011001, .length = 12},
            {.code = 0b001011010, .length = 9},
            {.code = 0b00101011, .length = 8},
            {.code = 0b00101001, .length = 8},
            {.code = 0b001001101, .length = 9},
            {.code = 0b001001001, .length = 9},
            {.code = 0b000111111, .length = 9},
            {.code = 0b000111000, .length = 9},
            {.code = 0b0001011100, .length = 10},
            {.code = 0b0001001101, .length = 10},
            {.code = 0b0001000010, .length = 10},
            {.code = 0b0000101111, .length = 10},
            {.code = 0b00001000011, .length = 11},
            {.code = 0b00000110000, .length = 11},
            {.code = 0b000000110101, .length = 12},
            {.code = 0b000000100100, .length = 12},
            {.code = 0b000000010100, .length = 12},
            {.code = 0b001000111, .length = 9},
            {.code = 0b00100010, .length = 8},
            {.code = 0b001000011, .length = 9},
            {.code = 0b000111100, .length = 9},
            {.code = 0b000111010, .length = 9},
            {.code = 0b000110001, .length = 9},
            {.code = 0b0001011000, .length = 10},
            {.code = 0b0001001100, .length = 10},
            {.code = 0b0001000011, .length = 10},
            {.code = 0b00001101010, .length = 11},
            {.code = 0b00001000111, .length = 11},
            {.code = 0b00000110110, .length = 11},
            {.code = 0b00000100110, .length = 11},
            {.code = 0b000000100111, .length = 12},
            {.code = 0b000000010111, .length = 12},
            {.code = 0b000000001111, .length = 12},
            {.code = 0b0001101101, .length = 10},
            {.code = 0b000110101, .length = 9},
            {.code = 0b000110011, .length = 9},
            {.code = 0b000101111, .length = 9},
            {.code = 0b0001011010, .length = 10},
            {.code = 0b0001010010, .length = 10},
            {.code = 0b0000111010, .length = 10},
            {.code = 0b0000111001, .length = 10},
            {.code = 0b0000110000, .length = 10},
            {.code = 0b00001001000, .length = 11},
            {.code = 0b00000111001, .length = 11},
            {.code = 0b00000101001, .length = 11},
            {.code = 0b00000010111, .length = 11},
            {.code = 0b000000011011, .length = 12},
            {.code = 0b0000000111110, .length = 13},
            {.code = 0b000000001001, .length = 12},
            {.code = 0b0001010110, .length = 10},
            {.code = 0b000101010, .length = 9},
            {.code = 0b000101000, .length = 9},
            {.code = 0b000100101, .length = 9},
            {.code = 0b0001000110, .length = 10},
            {.code = 0b0001000000, .length = 10},
            {.code = 0b0000110100, .length = 10},
            {.code = 0b0000101011, .length = 10},
            {.code = 0b00001000110, .length = 11},
            {.code = 0b00000110111, .length = 11},
            {.code = 0b00000101010, .length = 11},
            {.code = 0b00000011001, .length = 11},
            {.code = 0b000000011101, .length = 12},
            {.code = 0b000000010010, .length = 12},
            {.code = 0b000000001011, .length = 12},
            {.code = 0b0000000001011, .length = 13},
            {.code = 0b00001110110, .length = 11},
            {.code = 0b0001000100, .length = 10},
            {.code = 0b000011110, .length = 9},
            {.code = 0b0000110111, .length = 10},
            {.code = 0b0000110010, .length = 10},
            {.code = 0b0000101110, .length = 10},
            {.code = 0b00001001010, .length = 11},
            {.code = 0b00001000001, .length = 11},
            {.code = 0b00000110001, .length = 11},
            {.code = 0b00000100111, .length = 11},
            {.code = 0b00000011000, .length = 11},
            {.code = 0b00000010000, .length = 11},
            {.code = 0b000000010110, .length = 12},
            {.code = 0b000000001101, .length = 12},
            {.code = 0b0000000001110, .length = 13},
            {.code = 0b0000000000111, .length = 13},
            {.code = 0b00001011011, .length = 11},
            {.code = 0b0000101100, .length = 10},
            {.code = 0b0000100111, .length = 10},
            {.code = 0b0000100110, .length = 10},
            {.code = 0b0000100010, .length = 10},
            {.code = 0b00000111111, .length = 11},
            {.code = 0b00000110100, .length = 11},
            {.code = 0b00000101101, .length = 11},
            {.code = 0b00000011111, .length = 11},
            {.code = 0b000000110100, .length = 12},
            {.code = 0b000000011100, .length = 12},
            {.code = 0b000000010011, .length = 12},
            {.code = 0b000000001110, .length = 12},
            {.code = 0b000000001000, .length = 12},
            {.code = 0b0000000001001, .length = 13},
            {.code = 0b0000000000011, .length = 13},
            {.code = 0b000001111011, .length = 12},
            {.code = 0b00000111100, .length = 11},
            {.code = 0b00000111010, .length = 11},
            {.code = 0b00000110101, .length = 11},
            {.code = 0b00000101111, .length = 11},
            {.code = 0b00000101011, .length = 11},
            {.code = 0b00000100000, .length = 11},
            {.code = 0b00000010110, .length = 11},
            {.code = 0b000000100101, .length = 12},
            {.code = 0b000000011000, .length = 12},
            {.code = 0b000000010001, .length = 12},
            {.code = 0b000000001100, .length = 12},
            {.code = 0b0000000001111, .length = 13},
            {.code = 0b0000000001010, .length = 13},
            {.code = 0b000000000010, .length = 12},
            {.code = 0b0000000000001, .length = 13},
            {.code = 0b000001000111, .length = 12},
            {.code = 0b00000100101, .length = 11},
            {.code = 0b00000100010, .length = 11},
            {.code = 0b00000011110, .length = 11},
            {.code = 0b00000011100, .length = 11},
            {.code = 0b00000010100, .length = 11},
            {.code = 0b00000010001, .length = 11},
            {.code = 0b000000011010, .length = 12},
            {.code = 0b000000010101, .length = 12},
            {.code = 0b000000010000, .length = 12},
            {.code = 0b000000001010, .length = 12},
            {.code = 0b000000000110, .length = 12},
            {.code = 0b0000000001000, .length = 13},
            {.code = 0b0000000000110, .length = 13},
            {.code = 0b0000000000010, .length = 13},
            {.code = 0b0000000000000, .length = 13},
        });

        constexpr auto table_16 = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b0101, .length = 4},
            {.code = 0b001110, .length = 6},
            {.code = 0b00101100, .length = 8},
            {.code = 0b001001010, .length = 9},
            {.code = 0b000111111, .length = 9},
            {.code = 0b0001101110, .length = 10},
            {.code = 0b0001011101, .length = 10},
            {.code = 0b00010101100, .length = 11},
            {.code = 0b00010010101, .length = 11},
            {.code = 0b00010001010, .length = 11},
            {.code = 0b000011110010, .length = 12},
            {.code = 0b000011100001, .length = 12},
            {.code = 0b000011000011, .length = 12},
            {.code = 0b0000101111000, .length = 13},
            {.code = 0b000010001, .length = 9},
            {.code = 0b011, .length = 3},
            {.code = 0b0100, .length = 4},
            {.code = 0b001100, .length = 6},
            {.code = 0b0010100, .length = 7},
            {.code = 0b00100011, .length = 8},
            {.code = 0b000111110, .length = 9},
            {.code = 0b000110101, .length = 9},
            {.code = 0b000101111, .length = 9},
            {.code = 0b0001010011, .length = 10},
            {.code = 0b0001001011, .length = 10},
            {.code = 0b0001000100, .length = 10},
            {.code = 0b00001110111, .length = 11},
            {.code = 0b000011001001, .length = 12},
            {.code = 0b00001101011, .length = 11},
            {.code = 0b000011001111, .length = 12},
            {.code = 0b00001001, .length = 8},
            {.code = 0b001111, .length = 6},
            {.code = 0b001101, .length = 6},
            {.code = 0b0010111, .length = 7},
            {.code = 0b00100110, .length = 8},
            {.code = 0b001000011, .length = 9},
            {.code = 0b000111010, .length = 9},
            {.code = 0b0001100111, .length = 10},
            {.code = 0b0001011010, .length = 10},
            {.code = 0b00010100001, .length = 11},
            {.code = 0b0001001000, .length = 10},
            {.code = 0b00001111111, .length = 11},
            {.code = 0b00001110101, .length = 11},
            {.code = 0b00001101110, .length = 11},
            {.code = 0b000011010001, .length = 12},
            {.code = 0b000011001110, .length = 12},
            {.code = 0b000010000, .length = 9},
            {.code = 0b00101101, .length = 8},
            {.code = 0b0010101, .length = 7},
            {.code = 0b00100111, .length = 8},
            {.code = 0b001000101, .length = 9},
            {.code = 0b001000000, .length = 9},
            {.code = 0b0001110010, .length = 10},
            {.code = 0b0001100011, .length = 10},
            {.code = 0b0001010111, .length = 10},
            {.code = 0b00010011110, .length = 11},
            {.code = 0b00010001100, .length = 11},
            {.code = 0b000011111100, .length = 12},
            {.code = 0b000011010100, .length = 12},
            {.code = 0b000011000111, .length = 12},
            {.code = 0b0000110000011, .length = 13},
            {.code = 0b0000101101101, .length = 13},
            {.code = 0b0000011010, .length = 10},
            {.code = 0b001001011, .length = 9},
            {.code = 0b00100100, .length = 8},
            {.code = 0b001000100, .length = 9},
            {.code = 0b001000001, .length = 9},
            {.code = 0b0001110011, .length = 10},
            {.code = 0b0001100101, .length = 10},
            {.code = 0b00010110011, .length = 11},
            {.code = 0b00010100100, .length = 11},
            {.code = 0b00010011011, .length = 11},
            {.code = 0b000100001000, .length = 12},
            {.code = 0b000011110110, .length = 12},
            {.code = 0b000011100010, .length = 12},
            {.code = 0b0000110001011, .length = 13},
            {.code = 0b0000101111110, .length = 13},
            {.code = 0b0000101101010, .length = 13},
            {.code = 0b000001001, .length = 9},
            {.code = 0b001000010, .length = 9},
            {.code = 0b00011110, .length = 8},
            {.code = 0b000111011, .length = 9},
            {.code = 0b000111000, .length = 9},
            {.code = 0b0001100110, .length = 10},
            {.code = 0b00010111001, .length = 11},
            {.code = 0b00010101101, .length = 11},
            {.code = 0b000100001001, .length = 12},
            {.code = 0b00010001110, .length = 11},
            {.code = 0b000011111101, .length = 12},
            {.code = 0b000011101000, .length = 12},
            {.code = 0b0000110010000, .length = 13},
            {.code = 0b0000110000100, .length = 13},
            {.code = 0b0000101111010, .length = 13},
            {.code = 0b00000110111101, .length = 14},
            {.code = 0b0000010000, .length = 10},
            {.code = 0b0001101111, .length = 10},
            {.code = 0b000110110, .length = 9},
            {.code = 0b000110100, .length = 9},
            {.code = 0b0001100100, .length = 10},
            {.code = 0b00010111000, .length = 11},
            {.code = 0b00010110010, .length = 11},
            {.code = 0b00010100000, .length = 11},
            {.code = 0b00010000101, .length = 11},
            {.code = 0b000100000001, .length = 12},
            {.code = 0b000011110100, .length = 12},
            {.code = 0b000011100100, .length = 12},
            {.code = 0b000011011001, .length = 12},
            {.code = 0b0000110000001, .length = 13},
            {.code = 0b0000101101110, .length = 13},
            {.code = 0b00001011001011, .length = 14},
            {.code = 0b0000001010, .length = 10},
            {.code = 0b0001100010, .length = 10},
            {.code = 0b000110000, .length = 9},
            {.code = 0b0001011011, .length = 10},
            {.code = 0b0001011000, .length = 10},
            {.code = 0b00010100101, .length = 11},
            {.code = 0b00010011101, .length = 11},
            {.code = 0b00010010100, .length = 11},
            {.code = 0b000100000101, .length = 12},
            {.code = 0b000011111000, .length = 12},
            {.code = 0b0000110010111, .length = 13},
            {.code = 0b0000110001101, .length = 13},
            {.code = 0b0000101110100, .length = 13},
            {.code = 0b0000101111100, .length = 13},
            {.code = 0b000001101111001, .length = 15},
            {.code = 0b000001101110100, .length = 15},
            {.code = 0b0000001000, .length = 10},
            {.code = 0b0001010101, .length = 10},
            {.code = 0b0001010100, .length = 10},
            {.code = 0b0001010001, .length = 10},
            {.code = 0b00010011111, .length = 11},
            {.code = 0b00010011100, .length = 11},
            {.code = 0b00010001111, .length = 11},
            {.code = 0b000100000100, .length = 12},
            {.code = 0b000011111001, .length = 12},
            {.code = 0b0000110101011, .length = 13},
            {.code = 0b0000110010001, .length = 13},
            {.code = 0b0000110001000, .length = 13},
            {.code = 0b0000101111111, .length = 13},
            {.code = 0b00001011010111, .length = 14},
            {.code = 0b00001011001001, .length = 14},
            {.code = 0b00001011000100, .length = 14},
            {.code = 0b0000000111, .length = 10},
            {.code = 0b00010011010, .length = 11},
            {.code = 0b0001001100, .length = 10},
            {.code = 0b0001001001, .length = 10},
            {.code = 0b00010001101, .length = 11},
            {.code = 0b00010000011, .length = 11},
            {.code = 0b000100000000, .length = 12},
            {.code = 0b000011110101, .length = 12},
            {.code = 0b0000110101010, .length = 13},
            {.code = 0b0000110010110, .length = 13},
            {.code = 0b0000110001010, .length = 13},
            {.code = 0b0000110000000, .length = 13},
            {.code = 0b00001011011111, .length = 14},
            {.code = 0b0000101100111, .length = 13},
            {.code = 0b00001011000110, .length = 14},
            {.code = 0b0000101100000, .length = 13},
            {.code = 0b00000001011, .length = 11},
            {.code = 0b00010001011, .length = 11},
            {.code = 0b00010000001, .length = 11},
            {.code = 0b0001000011, .length = 10},
            {.code = 0b00001111101, .length = 11},
            {.code = 0b000011110111, .length = 12},
            {.code = 0b000011101001, .length = 12},
            {.code = 0b000011100101, .length = 12},
            {.code = 0b000011011011, .length = 12},
            {.code = 0b0000110001001, .length = 13},
            {.code = 0b00001011100111, .length = 14},
            {.code = 0b00001011100001, .length = 14},
            {.code = 0b00001011010000, .length = 14},
            {.code = 0b000001101110101, .length = 15},
            {.code = 0b000001101110010, .length = 15},
            {.code = 0b00000110110111, .length = 14},
            {.code = 0b0000000100, .length = 10},
            {.code = 0b000011110011, .length = 12},
            {.code = 0b00001111000, .length = 11},
            {.code = 0b00001110110, .length = 11},
            {.code = 0b00001110011, .length = 11},
            {.code = 0b000011100011, .length = 12},
            {.code = 0b000011011111, .length = 12},
            {.code = 0b0000110001100, .length = 13},
            {.code = 0b00001011101010, .length = 14},
            {.code = 0b00001011100110, .length = 14},
            {.code = 0b00001011100000, .length = 14},
            {.code = 0b00001011010001, .length = 14},
            {.code = 0b00001011001000, .length = 14},
            {.code = 0b00001011000010, .length = 14},
            {.code = 0b0000011011111, .length = 13},
            {.code = 0b00000110110100, .length = 14},
            {.code = 0b00000000110, .length = 11},
            {.code = 0b000011001010, .length = 12},
            {.code = 0b000011100000, .length = 12},
            {.code = 0b000011011110, .length = 12},
            {.code = 0b000011011010, .length = 12},
            {.code = 0b000011011000, .length = 12},
            {.code = 0b0000110000101, .length = 13},
            {.code = 0b0000110000010, .length = 13},
            {.code = 0b0000101111101, .length = 13},
            {.code = 0b0000101101100, .length = 13},
            {.code = 0b000001101111000, .length = 15},
            {.code = 0b00000110111011, .length = 14},
            {.code = 0b00001011000011, .length = 14},
            {.code = 0b00000110111000, .length = 14},
            {.code = 0b00000110110101, .length = 14},
            {.code = 0b0000011011000000, .length = 16},
            {.code = 0b00000000100, .length = 11},
            {.code = 0b00001011101011, .length = 14},
            {.code = 0b000011010011, .length = 12},
            {.code = 0b000011010010, .length = 12},
            {.code = 0b000011010000, .length = 12},
            {.code = 0b0000101110010, .length = 13},
            {.code = 0b0000101111011, .length = 13},
            {.code = 0b00001011011110, .length = 14},
            {.code = 0b00001011010011, .length = 14},
            {.code = 0b00001011001010, .length = 14},
            {.code = 0b0000011011000111, .length = 16},
            {.code = 0b000001101110011, .length = 15},
            {.code = 0b000001101101101, .length = 15},
            {.code = 0b000001101101100, .length = 15},
            {.code = 0b00000110110000011, .length = 17},
            {.code = 0b000001101100001, .length = 15},
            {.code = 0b00000000010, .length = 11},
            {.code = 0b0000101111001, .length = 13},
            {.code = 0b0000101110001, .length = 13},
            {.code = 0b00001100110, .length = 11},
            {.code = 0b000010111011, .length = 12},
            {.code = 0b00001011010110, .length = 14},
            {.code = 0b00001011010010, .length = 14},
            {.code = 0b0000101100110, .length = 13},
            {.code = 0b00001011000111, .length = 14},
            {.code = 0b00001011000101, .length = 14},
            {.code = 0b000001101100010, .length = 15},
            {.code = 0b0000011011000110, .length = 16},
            {.code = 0b000001101100111, .length = 15},
            {.code = 0b00000110110000010, .length = 17},
            {.code = 0b000001101100110, .length = 15},
            {.code = 0b00000110110010, .length = 14},
            {.code = 0b00000000000, .length = 11},
            {.code = 0b000001100, .length = 9},
            {.code = 0b00001010, .length = 8},
            {.code = 0b00000111, .length = 8},
            {.code = 0b000001011, .length = 9},
            {.code = 0b000001010, .length = 9},
            {.code = 0b0000010001, .length = 10},
            {.code = 0b0000001011, .length = 10},
            {.code = 0b0000001001, .length = 10},
            {.code = 0b00000001101, .length = 11},
            {.code = 0b00000001100, .length = 11},
            {.code = 0b00000001010, .length = 11},
            {.code = 0b00000000111, .length = 11},
            {.code = 0b00000000101, .length = 11},
            {.code = 0b00000000011, .length = 11},
            {.code = 0b00000000001, .length = 11},
            {.code = 0b00000011, .length = 8},
        });

        constexpr auto table_24 = std::to_array<layer3::huffman_code>({
            {.code = 0b1111, .length = 4},          {.code = 0b1101, .length = 4},
            {.code = 0b101110, .length = 6},        {.code = 0b1010000, .length = 7},
            {.code = 0b10010010, .length = 8},      {.code = 0b100000110, .length = 9},
            {.code = 0b011111000, .length = 9},     {.code = 0b0110110010, .length = 10},
            {.code = 0b0110101010, .length = 10},   {.code = 0b01010011101, .length = 11},
            {.code = 0b01010001101, .length = 11},  {.code = 0b01010001001, .length = 11},
            {.code = 0b01001101101, .length = 11},  {.code = 0b01000000101, .length = 11},
            {.code = 0b010000001000, .length = 12}, {.code = 0b001011000, .length = 9},
            {.code = 0b1110, .length = 4},          {.code = 0b1100, .length = 4},
            {.code = 0b10101, .length = 5},         {.code = 0b100110, .length = 6},
            {.code = 0b1000111, .length = 7},       {.code = 0b10000010, .length = 8},
            {.code = 0b01111010, .length = 8},      {.code = 0b011011000, .length = 9},
            {.code = 0b011010001, .length = 9},     {.code = 0b011000110, .length = 9},
            {.code = 0b0101000111, .length = 10},   {.code = 0b0101011001, .length = 10},
            {.code = 0b0100111111, .length = 10},   {.code = 0b0100101001, .length = 10},
            {.code = 0b0100010111, .length = 10},   {.code = 0b00101010, .length = 8},
            {.code = 0b101111, .length = 6},        {.code = 0b10110, .length = 5},
            {.code = 0b101001, .length = 6},        {.code = 0b1001010, .length = 7},
            {.code = 0b1000100, .length = 7},       {.code = 0b10000000, .length = 8},
            {.code = 0b01111000, .length = 8},      {.code = 0b011011101, .length = 9},
            {.code = 0b011001111, .length = 9},     {.code = 0b011000010, .length = 9},
            {.code = 0b010110110, .length = 9},     {.code = 0b0101010100, .length = 10},
            {.code = 0b0100111011, .length = 10},   {.code = 0b0100100111, .length = 10},
            {.code = 0b01000011101, .length = 11},  {.code = 0b0010010, .length = 7},
            {.code = 0b1010001, .length = 7},       {.code = 0b100111, .length = 6},
            {.code = 0b1001011, .length = 7},       {.code = 0b1000110, .length = 7},
            {.code = 0b10000110, .length = 8},      {.code = 0b01111101, .length = 8},
            {.code = 0b01110100, .length = 8},      {.code = 0b011011100, .length = 9},
            {.code = 0b011001100, .length = 9},     {.code = 0b010111110, .length = 9},
            {.code = 0b010110010, .length = 9},     {.code = 0b0101000101, .length = 10},
            {.code = 0b0100110111, .length = 10},   {.code = 0b0100100101, .length = 10},
            {.code = 0b0100001111, .length = 10},   {.code = 0b0010000, .length = 7},
            {.code = 0b10010011, .length = 8},      {.code = 0b1001000, .length = 7},
            {.code = 0b1000101, .length = 7},       {.code = 0b10000111, .length = 8},
            {.code = 0b01111111, .length = 8},      {.code = 0b01110110, .length = 8},
            {.code = 0b01110000, .length = 8},      {.code = 0b011010010, .length = 9},
            {.code = 0b011001000, .length = 9},     {.code = 0b010111100, .length = 9},
            {.code = 0b0101100000, .length = 10},   {.code = 0b0101000011, .length = 10},
            {.code = 0b0100110010, .length = 10},   {.code = 0b0100011101, .length = 10},
            {.code = 0b01000011100, .length = 11},  {.code = 0b0001110, .length = 7},
            {.code = 0b100000111, .length = 9},     {.code = 0b1000010, .length = 7},
            {.code = 0b10000001, .length = 8},      {.code = 0b01111110, .length = 8},
            {.code = 0b01110111, .length = 8},      {.code = 0b01110010, .length = 8},
            {.code = 0b011010110, .length = 9},     {.code = 0b011001010, .length = 9},
            {.code = 0b011000000, .length = 9},     {.code = 0b010110100, .length = 9},
            {.code = 0b0101010101, .length = 10},   {.code = 0b0100111101, .length = 10},
            {.code = 0b0100101101, .length = 10},   {.code = 0b0100011001, .length = 10},
            {.code = 0b0100000110, .length = 10},   {.code = 0b0001100, .length = 7},
            {.code = 0b011111001, .length = 9},     {.code = 0b01111011, .length = 8},
            {.code = 0b01111001, .length = 8},      {.code = 0b01110101, .length = 8},
            {.code = 0b01110001, .length = 8},      {.code = 0b011010111, .length = 9},
            {.code = 0b011001110, .length = 9},     {.code = 0b011000011, .length = 9},
            {.code = 0b010111001, .length = 9},     {.code = 0b0101011011, .length = 10},
            {.code = 0b0101001010, .length = 10},   {.code = 0b0100110100, .length = 10},
            {.code = 0b0100100011, .length = 10},   {.code = 0b0100010000, .length = 10},
            {.code = 0b01000001000, .length = 11},  {.code = 0b0001010, .length = 7},
            {.code = 0b0110110011, .length = 10},   {.code = 0b01110011, .length = 8},
            {.code = 0b01101111, .length = 8},      {.code = 0b01101101, .length = 8},
            {.code = 0b011010011, .length = 9},     {.code = 0b011001011, .length = 9},
            {.code = 0b011000100, .length = 9},     {.code = 0b010111011, .length = 9},
            {.code = 0b0101100001, .length = 10},   {.code = 0b0101001100, .length = 10},
            {.code = 0b0100111001, .length = 10},   {.code = 0b0100101010, .length = 10},
            {.code = 0b0100011011, .length = 10},   {.code = 0b01000010011, .length = 11},
            {.code = 0b00101111101, .length = 11},  {.code = 0b00010001, .length = 8},
            {.code = 0b0110101011, .length = 10},   {.code = 0b011010100, .length = 9},
            {.code = 0b011010000, .length = 9},     {.code = 0b011001101, .length = 9},
            {.code = 0b011001001, .length = 9},     {.code = 0b011000001, .length = 9},
            {.code = 0b010111010, .length = 9},     {.code = 0b010110001, .length = 9},
            {.code = 0b010101001, .length = 9},     {.code = 0b0101000000, .length = 10},
            {.code = 0b0100101111, .length = 10},   {.code = 0b0100011110, .length = 10},
            {.code = 0b0100001100, .length = 10},   {.code = 0b01000000010, .length = 11},
            {.code = 0b00101111001, .length = 11},  {.code = 0b00010000, .length = 8},
            {.code = 0b0101001111, .length = 10},   {.code = 0b011000111, .length = 9},
            {.code = 0b011000101, .length = 9},     {.code = 0b010111111, .length = 9},
            {.code = 0b010111101, .length = 9},     {.code = 0b010110101, .length = 9},
            {.code = 0b010101110, .length = 9},     {.code = 0b0101001101, .length = 10},
            {.code = 0b0101000001, .length = 10},   {.code = 0b0100110001, .length = 10},
            {.code = 0b0100100001, .length = 10},   {.code = 0b0100010011, .length = 10},
            {.code = 0b01000001001, .length = 11},  {.code = 0b00101111011, .length = 11},
            {.code = 0b00101110011, .length = 11},  {.code = 0b00001011, .length = 8},
            {.code = 0b01010011100, .length = 11},  {.code = 0b010111000, .length = 9},
            {.code = 0b010110111, .length = 9},     {.code = 0b010110011, .length = 9},
            {.code = 0b010101111, .length = 9},     {.code = 0b0101011000, .length = 10},
            {.code = 0b0101001011, .length = 10},   {.code = 0b0100111010, .length = 10},
            {.code = 0b0100110000, .length = 10},   {.code = 0b0100100010, .length = 10},
            {.code = 0b0100010101, .length = 10},   {.code = 0b01000010010, .length = 11},
            {.code = 0b00101111111, .length = 11},  {.code = 0b00101110101, .length = 11},
            {.code = 0b00101101110, .length = 11},  {.code = 0b00001010, .length = 8},
            {.code = 0b01010001100, .length = 11},  {.code = 0b0101011010, .length = 10},
            {.code = 0b010101011, .length = 9},     {.code = 0b010101000, .length = 9},
            {.code = 0b010100100, .length = 9},     {.code = 0b0100111110, .length = 10},
            {.code = 0b0100110101, .length = 10},   {.code = 0b0100101011, .length = 10},
            {.code = 0b0100011111, .length = 10},   {.code = 0b0100010100, .length = 10},
            {.code = 0b0100000111, .length = 10},   {.code = 0b01000000001, .length = 11},
            {.code = 0b00101110111, .length = 11},  {.code = 0b00101110000, .length = 11},
            {.code = 0b00101101010, .length = 11},  {.code = 0b00000110, .length = 8},
            {.code = 0b01010001000, .length = 11},  {.code = 0b0101000010, .length = 10},
            {.code = 0b0100111100, .length = 10},   {.code = 0b0100111000, .length = 10},
            {.code = 0b0100110011, .length = 10},   {.code = 0b0100101110, .length = 10},
            {.code = 0b0100100100, .length = 10},   {.code = 0b0100011100, .length = 10},
            {.code = 0b0100001101, .length = 10},   {.code = 0b0100000101, .length = 10},
            {.code = 0b01000000000, .length = 11},  {.code = 0b00101111000, .length = 11},
            {.code = 0b00101110010, .length = 11},  {.code = 0b00101101100, .length = 11},
            {.code = 0b00101100111, .length = 11},  {.code = 0b00000100, .length = 8},
            {.code = 0b01001101100, .length = 11},  {.code = 0b0100101100, .length = 10},
            {.code = 0b0100101000, .length = 10},   {.code = 0b0100100110, .length = 10},
            {.code = 0b0100100000, .length = 10},   {.code = 0b0100011010, .length = 10},
            {.code = 0b0100010001, .length = 10},   {.code = 0b0100001010, .length = 10},
            {.code = 0b01000000011, .length = 11},  {.code = 0b00101111100, .length = 11},
            {.code = 0b00101110110, .length = 11},  {.code = 0b00101110001, .length = 11},
            {.code = 0b00101101101, .length = 11},  {.code = 0b00101101001, .length = 11},
            {.code = 0b00101100101, .length = 11},  {.code = 0b00000010, .length = 8},
            {.code = 0b010000001001, .length = 12}, {.code = 0b0100011000, .length = 10},
            {.code = 0b0100010110, .length = 10},   {.code = 0b0100010010, .length = 10},
            {.code = 0b0100001011, .length = 10},   {.code = 0b0100001000, .length = 10},
            {.code = 0b0100000011, .length = 10},   {.code = 0b00101111110, .length = 11},
            {.code = 0b00101111010, .length = 11},  {.code = 0b00101110100, .length = 11},
            {.code = 0b00101101111, .length = 11},  {.code = 0b00101101011, .length = 11},
            {.code = 0b00101101000, .length = 11},  {.code = 0b00101100110, .length = 11},
            {.code = 0b00101100100, .length = 11},  {.code = 0b00000000, .length = 8},
            {.code = 0b00101011, .length = 8},      {.code = 0b0010100, .length = 7},
            {.code = 0b0010011, .length = 7},       {.code = 0b0010001, .length = 7},
            {.code = 0b0001111, .length = 7},       {.code = 0b0001101, .length = 7},
            {.code = 0b0001011, .length = 7},       {.code = 0b0001001, .length = 7},
            {.code = 0b0000111, .length = 7},       {.code = 0b0000110, .length = 7},
            {.code = 0b0000100, .length = 7},       {.code = 0b00000111, .length = 8},
            {.code = 0b00000101, .length = 8},      {.code = 0b00000011, .length = 8},
            {.code = 0b00000001, .length = 8},      {.code = 0b0011, .length = 4},
        });

        constexpr auto quad_a = std::to_array<layer3::huffman_code>({
            {.code = 0b1, .length = 1},
            {.code = 0b0101, .length = 4},
            {.code = 0b0100, .length = 4},
            {.code = 0b00101, .length = 5},
            {.code = 0b0110, .length = 4},
            {.code = 0b000101, .length = 6},
            {.code = 0b00100, .length = 5},
            {.code = 0b000100, .length = 6},
            {.code = 0b0111, .length = 4},
            {.code = 0b00011, .length = 5},
            {.code = 0b00110, .length = 5},
            {.code = 0b000000, .length = 6},
            {.code = 0b00111, .length = 5},
            {.code = 0b000010, .length = 6},
            {.code = 0b000011, .length = 6},
            {.code = 0b000001, .length = 6},
        });

        constexpr auto quad_b = std::to_array<layer3::huffman_code>({
            {.code = 0b1111, .length = 4},
            {.code = 0b1110, .length = 4},
            {.code = 0b1101, .length = 4},
            {.code = 0b1100, .length = 4},
            {.code = 0b1011, .length = 4},
            {.code = 0b1010, .length = 4},
            {.code = 0b1001, .length = 4},
            {.code = 0b1000, .length = 4},
            {.code = 0b0111, .length = 4},
            {.code = 0b0110, .length = 4},
            {.code = 0b0101, .length = 4},
            {.code = 0b0100, .length = 4},
            {.code = 0b0011, .length = 4},
            {.code = 0b0010, .length = 4},
            {.code = 0b0001, .length = 4},
            {.code = 0b0000, .length = 4},
        });

        constexpr auto window_half = std::to_array<std::int32_t>({
            0,      -1,     -1,     -1,     -1,     -1,     -1,     -2,     -2,     -2,     -2,     -3,
            -3,     -4,     -4,     -5,     -5,     -6,     -7,     -7,     -8,     -9,     -10,    -11,
            -13,    -14,    -16,    -17,    -19,    -21,    -24,    -26,    -29,    -31,    -35,    -38,
            -41,    -45,    -49,    -53,    -58,    -63,    -68,    -73,    -79,    -85,    -91,    -97,
            -104,   -111,   -117,   -125,   -132,   -139,   -147,   -154,   -161,   -169,   -176,   -183,
            -190,   -196,   -202,   -208,   213,    218,    222,    225,    227,    228,    228,    227,
            224,    221,    215,    208,    200,    189,    177,    163,    146,    127,    106,    83,
            57,     29,     -2,     -36,    -72,    -111,   -153,   -197,   -244,   -294,   -347,   -401,
            -459,   -519,   -581,   -645,   -711,   -779,   -848,   -919,   -991,   -1064,  -1137,  -1210,
            -1283,  -1356,  -1428,  -1498,  -1567,  -1634,  -1698,  -1759,  -1817,  -1870,  -1919,  -1962,
            -2001,  -2032,  -2057,  -2075,  -2085,  -2087,  -2080,  -2063,  2037,   2000,   1952,   1893,
            1822,   1739,   1644,   1535,   1414,   1280,   1131,   970,    794,    605,    402,    185,
            -45,    -288,   -545,   -814,   -1095,  -1388,  -1692,  -2006,  -2330,  -2663,  -3004,  -3351,
            -3705,  -4063,  -4425,  -4788,  -5153,  -5517,  -5879,  -6237,  -6589,  -6935,  -7271,  -7597,
            -7910,  -8209,  -8491,  -8755,  -8998,  -9219,  -9416,  -9585,  -9727,  -9838,  -9916,  -9959,
            -9966,  -9935,  -9863,  -9750,  -9592,  -9389,  -9139,  -8840,  -8492,  -8092,  -7640,  -7134,
            6574,   5959,   5288,   4561,   3776,   2935,   2037,   1082,   70,     -998,   -2122,  -3300,
            -4533,  -5818,  -7154,  -8540,  -9975,  -11455, -12980, -14548, -16155, -17799, -19478, -21189,
            -22929, -24694, -26482, -28289, -30112, -31947, -33791, -35640, -37489, -39336, -41176, -43006,
            -44821, -46617, -48390, -50137, -51853, -53534, -55178, -56778, -58333, -59838, -61289, -62684,
            -64019, -65290, -66494, -67629, -68692, -69679, -70590, -71420, -72169, -72835, -73415, -73908,
            -74313, -74630, -74856, -74992, 75038,
        });

        constexpr auto alias_coefficients =
            std::to_array<double>({-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037});

        constexpr auto layer1_bitrates = std::to_array<std::array<std::uint32_t, 15>>({
            {0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448},
            {0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256},
        });

        constexpr auto layer2_bitrates =
            std::to_array<std::uint32_t>({0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384});

        constexpr auto table(std::span<const layer3::huffman_code> codes, std::uint32_t size,
                             std::uint32_t linbits) noexcept -> layer3::pair_table {
            return {.codes = codes, .size = size, .linbits = linbits};
        }

        auto make_transforms() noexcept -> layer3::transform_tables {
            auto made = layer3::transform_tables{};
            for (auto i = 0uz; i < 512; i++) {
                const auto mirrored = i <= 256 ? i : 512 - i;
                const auto sign = i <= 256 || mirrored % 64 == 0 ? 1.0 : -1.0;
                made.synthesis_window[i] = static_cast<float>(sign * window_half[mirrored] / 65'536.0);
            }

            const auto long_sine = [](std::size_t i) -> double {
                return std::sin(std::numbers::pi / 36 * (static_cast<double>(i) + 0.5));
            };
            const auto short_sine = [](std::size_t i) -> double {
                return std::sin(std::numbers::pi / 12 * (static_cast<double>(i) + 0.5));
            };
            for (auto i = 0uz; i < 36; i++) {
                made.block_windows[0][i] = static_cast<float>(long_sine(i));
                made.block_windows[2][i] = made.block_windows[0][i];

                const auto start = i < 18 ? long_sine(i) : i < 24 ? 1.0 : i < 30 ? short_sine(i - 18) : 0.0;
                const auto stop = i < 6 ? 0.0 : i < 12 ? short_sine(i - 6) : i < 18 ? 1.0 : long_sine(i);
                made.block_windows[1][i] = static_cast<float>(start);
                made.block_windows[3][i] = static_cast<float>(stop);
            }
            for (auto i = 0uz; i < 12; i++) {
                made.short_window[i] = static_cast<float>(short_sine(i));
            }
            for (auto i = 0uz; i < alias_coefficients.size(); i++) {
                const auto norm = std::sqrt(1.0 + (alias_coefficients[i] * alias_coefficients[i]));
                made.alias_cs[i] = static_cast<float>(1.0 / norm);
                made.alias_ca[i] = static_cast<float>(alias_coefficients[i] / norm);
            }

            return made;
        }
    } // namespace

    const std::array<layer3::pair_table, 32> layer3::pair_tables = {
        layer3::pair_table{},   table(table_1, 2, 0),   table(table_2, 3, 0),    table(table_3, 3, 0),
        layer3::pair_table{},   table(table_5, 4, 0),   table(table_6, 4, 0),    table(table_7, 6, 0),
        table(table_8, 6, 0),   table(table_9, 6, 0),   table(table_10, 8, 0),   table(table_11, 8, 0),
        table(table_12, 8, 0),  table(table_13, 16, 0), layer3::pair_table{},    table(table_15, 16, 0),
        table(table_16, 16, 1), table(table_16, 16, 2), table(table_16, 16, 3),  table(table_16, 16, 4),
        table(table_16, 16, 6), table(table_16, 16, 8), table(table_16, 16, 10), table(table_16, 16, 13),
        table(table_24, 16, 4), table(table_24, 16, 5), table(table_24, 16, 6),  table(table_24, 16, 7),
        table(table_24, 16, 8), table(table_24, 16, 9), table(table_24, 16, 11), table(table_24, 16, 13),
    };

    const std::array<std::array<layer3::huffman_code, 16>, 2> layer3::quad_tables = {quad_a, quad_b};

    const std::array<std::array<std::uint16_t, layer3::long_band_count + 1>, 9> layer3::long_bands =
        std::to_array<std::array<std::uint16_t, layer3::long_band_count + 1>>({
            {
                0,  4,  8,   12,  16,  20,  24,  30,  36,  44,  52,  62,
                74, 90, 110, 134, 162, 196, 238, 288, 342, 418, 576,
            },
            {
                0,  4,  8,   12,  16,  20,  24,  30,  36,  42,  50,  60,
                72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576,
            },
            {
                0,  4,   8,   12,  16,  20,  24,  30,  36,  44,  54,  66,
                82, 102, 126, 156, 194, 240, 296, 364, 448, 550, 576,
            },
            {
                0,   6,   12,  18,  24,  30,  36,  44,  54,  66,  80,  96,
                116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576,
            },
            {
                0,   6,   12,  18,  24,  30,  36,  44,  54,  66,  80,  96,
                114, 136, 162, 194, 232, 278, 332, 394, 464, 540, 576,
            },
            {
                0,   6,   12,  18,  24,  30,  36,  44,  54,  66,  80,  96,
                116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576,
            },
            {
                0,   6,   12,  18,  24,  30,  36,  44,  54,  66,  80,  96,
                116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576,
            },
            {
                0,   6,   12,  18,  24,  30,  36,  44,  54,  66,  80,  96,
                116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576,
            },
            {
                0,   12,  24,  36,  48,  60,  72,  88,  108, 132, 160, 192,
                232, 280, 336, 400, 476, 566, 568, 570, 572, 574, 576,
            },
        });

    const std::array<std::array<std::uint16_t, layer3::short_band_count + 1>, 9> layer3::short_bands =
        std::to_array<std::array<std::uint16_t, layer3::short_band_count + 1>>({
            {0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192},
            {0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192},
            {0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192},
            {0, 4, 8, 12, 18, 24, 32, 42, 56, 74, 100, 132, 174, 192},
            {0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 136, 180, 192},
            {0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192},
            {0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192},
            {0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192},
            {0, 8, 16, 24, 36, 52, 72, 96, 124, 160, 162, 164, 166, 192},
        });

    const std::array<std::uint8_t, layer3::long_band_count> layer3::pretab = {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0,
    };

    const std::array<std::array<std::uint8_t, 2>, 16> layer3::slen =
        std::to_array<std::array<std::uint8_t, 2>>({
            {0, 0},
            {0, 1},
            {0, 2},
            {0, 3},
            {3, 0},
            {1, 1},
            {1, 2},
            {1, 3},
            {2, 1},
            {2, 2},
            {2, 3},
            {3, 1},
            {3, 2},
            {3, 3},
            {4, 2},
            {4, 3},
        });

    const std::array<std::array<std::array<std::uint8_t, 4>, 3>, 6> layer3::lsf_partitions =
        std::to_array<std::array<std::array<std::uint8_t, 4>, 3>>({
            {{{6, 5, 5, 5}, {9, 9, 9, 9}, {6, 9, 9, 9}}},
            {{{6, 5, 7, 3}, {9, 9, 12, 6}, {6, 9, 12, 6}}},
            {{{11, 10, 0, 0}, {18, 18, 0, 0}, {15, 18, 0, 0}}},
            {{{7, 7, 7, 0}, {12, 12, 12, 0}, {6, 15, 12, 0}}},
            {{{6, 6, 6, 3}, {12, 9, 9, 6}, {6, 12, 9, 6}}},
            {{{8, 8, 5, 0}, {15, 12, 9, 0}, {6, 18, 9, 0}}},
        });

    auto layer3::header::bitrate() const noexcept -> std::uint32_t {
        const auto first = version == layer3::version::mpeg1;
        if (layer == 1) {
            return layer1_bitrates[first ? 0 : 1][bitrate_index] * 1'000;
        }
        if (layer == 2 && first) {
            return layer2_bitrates[bitrate_index] * 1'000;
        }

        return (first ? mpeg1_bitrates : mpeg2_bitrates)[bitrate_index] * 1'000;
    }

    auto layer3::header::samples() const noexcept -> std::uint32_t {
        if (layer == 1) {
            return 384;
        }

        return layer == 3 && version != layer3::version::mpeg1 ? 576 : 1'152;
    }

    auto layer3::header::size() const noexcept -> std::uint32_t {
        if (bitrate_index == 0) {
            return 0;
        }

        const auto padded = padding ? 1U : 0U;
        if (layer == 1) {
            return ((12 * bitrate() / rate()) + padded) * 4;
        }

        return (samples() / 8 * bitrate() / rate()) + padded;
    }

    auto layer3::header::side_size() const noexcept -> std::uint32_t {
        if (layer != 3) {
            return 0;
        }
        if (version == layer3::version::mpeg1) {
            return channels() == 1 ? 17 : 32;
        }

        return channels() == 1 ? 9 : 17;
    }

    auto layer3::read_header(std::span<const std::byte> bytes) noexcept -> std::optional<layer3::header> {
        if (bytes.size() < 4) {
            return std::nullopt;
        }

        auto bits = detail::fast_bit_reader{bytes.first(4)};
        const auto sync = bits.bits(11);
        const auto version = bits.bits(2);
        const auto layer = bits.bits(2);
        auto read = layer3::header{
            .checksum = !bits.flag(),
            .bitrate_index = static_cast<std::uint8_t>(bits.bits(4)),
        };
        const auto rate = bits.bits(2);
        if (sync != 0x7ff || version == 1 || layer == 0 || read.bitrate_index == 15 || rate == 3) {
            return std::nullopt;
        }

        read.version = version == 3   ? layer3::version::mpeg1
                       : version == 2 ? layer3::version::mpeg2
                                      : layer3::version::mpeg2_5;
        read.layer = static_cast<std::uint8_t>(4 - layer);
        read.rate_index = static_cast<std::uint8_t>((static_cast<std::uint32_t>(read.version) * 3) + rate);
        read.padding = bits.flag();
        read.private_bit = bits.flag();
        read.mode = static_cast<std::uint8_t>(bits.bits(2));
        read.mode_extension = static_cast<std::uint8_t>(bits.bits(2));
        read.copyright = bits.flag();
        read.original = bits.flag();
        read.emphasis = static_cast<std::uint8_t>(bits.bits(2));
        if (read.emphasis == 2 || (read.layer != 3 && read.version == layer3::version::mpeg2_5)) {
            return std::nullopt;
        }

        return read;
    }

    auto layer3::write_header(const layer3::header& header) noexcept -> std::array<std::byte, 4> {
        constexpr auto version_bits = std::to_array<std::uint32_t>({3, 2, 0});
        const auto rate = header.rate_index % 3U;
        const auto value = (0x7ffU << 21) | (version_bits[static_cast<std::size_t>(header.version)] << 19) |
                           ((4U - header.layer) << 17) | ((header.checksum ? 0U : 1U) << 16) |
                           (std::uint32_t{header.bitrate_index} << 12) | (rate << 10) |
                           ((header.padding ? 1U : 0U) << 9) | ((header.private_bit ? 1U : 0U) << 8) |
                           (std::uint32_t{header.mode} << 6) | (std::uint32_t{header.mode_extension} << 4) |
                           ((header.copyright ? 1U : 0U) << 3) | ((header.original ? 1U : 0U) << 2) |
                           header.emphasis;
        return {
            static_cast<std::byte>(value >> 24),
            static_cast<std::byte>((value >> 16) & 0xff),
            static_cast<std::byte>((value >> 8) & 0xff),
            static_cast<std::byte>(value & 0xff),
        };
    }

    auto layer3::same_stream(const layer3::header& first, const layer3::header& second) noexcept -> bool {
        return first.version == second.version && first.layer == second.layer &&
               first.rate_index == second.rate_index && first.channels() == second.channels() &&
               (first.bitrate_index == 0) == (second.bitrate_index == 0);
    }

    auto layer3::checksum(std::span<const std::byte> bytes) noexcept -> std::uint16_t {
        auto crc = std::uint32_t{0xffff};
        for (const auto byte : bytes) {
            crc ^= std::to_integer<std::uint32_t>(byte) << 8;
            for (auto i = 0; i < 8; i++) {
                crc = (crc & 0x8000) != 0 ? (crc << 1) ^ 0x8005 : crc << 1;
            }
        }

        return static_cast<std::uint16_t>(crc & 0xffff);
    }

    auto layer3::read_side_info(const layer3::header& header, std::span<const std::byte> bytes) noexcept
        -> std::optional<layer3::side_info> {
        if (bytes.size() < header.side_size()) {
            return std::nullopt;
        }

        const auto first = header.version == layer3::version::mpeg1;
        const auto channels = header.channels();
        auto bits = detail::fast_bit_reader{bytes.first(header.side_size())};
        auto read = layer3::side_info{.main_data_begin = bits.bits(first ? 9 : 8)};
        read.private_bits = bits.bits(first ? (channels == 1 ? 5 : 3) : (channels == 1 ? 1 : 2));
        if (first) {
            for (auto channel = 0uz; channel < channels; channel++) {
                for (auto& group : read.scfsi[channel]) {
                    group = bits.flag();
                }
            }
        }

        for (auto index = 0uz; index < header.granules(); index++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                auto& granule = read.granules[index][channel];
                granule.part2_3_length = bits.bits(12);
                granule.big_values = bits.bits(9);
                granule.global_gain = bits.bits(8);
                granule.scalefac_compress = bits.bits(first ? 4 : 9);
                granule.window_switching = bits.flag();
                if (granule.window_switching) {
                    granule.block_type = static_cast<std::uint8_t>(bits.bits(2));
                    granule.mixed_block = bits.flag();
                    granule.table_select[0] = static_cast<std::uint8_t>(bits.bits(5));
                    granule.table_select[1] = static_cast<std::uint8_t>(bits.bits(5));
                    for (auto& gain : granule.subblock_gain) {
                        gain = static_cast<std::uint8_t>(bits.bits(3));
                    }
                    if (granule.block_type == 0) {
                        return std::nullopt;
                    }
                } else {
                    for (auto& select : granule.table_select) {
                        select = static_cast<std::uint8_t>(bits.bits(5));
                    }

                    granule.region0_count = static_cast<std::uint8_t>(bits.bits(4));
                    granule.region1_count = static_cast<std::uint8_t>(bits.bits(3));
                }

                granule.preflag = first ? bits.flag() : false;
                granule.scalefac_scale = bits.flag();
                granule.count1_table = bits.flag();
                if (granule.big_values > layer3::granule_lines / 2) {
                    return std::nullopt;
                }
            }
        }

        return read;
    }

    auto layer3::write_side_info(const layer3::header& header, const layer3::side_info& side,
                                 std::vector<std::byte>& into) -> void {
        const auto first = header.version == layer3::version::mpeg1;
        const auto channels = header.channels();
        auto bits = detail::bit_writer{into};
        bits.bits(side.main_data_begin, first ? 9 : 8);
        bits.bits(side.private_bits, first ? (channels == 1 ? 5 : 3) : (channels == 1 ? 1 : 2));
        if (first) {
            for (auto channel = 0uz; channel < channels; channel++) {
                for (const auto group : side.scfsi[channel]) {
                    bits.bits(group ? 1 : 0, 1);
                }
            }
        }

        for (auto index = 0uz; index < header.granules(); index++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto& granule = side.granules[index][channel];
                bits.bits(granule.part2_3_length, 12);
                bits.bits(granule.big_values, 9);
                bits.bits(granule.global_gain, 8);
                bits.bits(granule.scalefac_compress, first ? 4 : 9);
                bits.bits(granule.window_switching ? 1 : 0, 1);
                if (granule.window_switching) {
                    bits.bits(granule.block_type, 2);
                    bits.bits(granule.mixed_block ? 1 : 0, 1);
                    bits.bits(granule.table_select[0], 5);
                    bits.bits(granule.table_select[1], 5);
                    for (const auto gain : granule.subblock_gain) {
                        bits.bits(gain, 3);
                    }
                } else {
                    for (const auto select : granule.table_select) {
                        bits.bits(select, 5);
                    }

                    bits.bits(granule.region0_count, 4);
                    bits.bits(granule.region1_count, 3);
                }
                if (first) {
                    bits.bits(granule.preflag ? 1 : 0, 1);
                }

                bits.bits(granule.scalefac_scale ? 1 : 0, 1);
                bits.bits(granule.count1_table ? 1 : 0, 1);
            }
        }
    }

    auto layer3::regions_of(const layer3::header& header, const layer3::granule& granule) noexcept
        -> layer3::regions {
        const auto& bands = layer3::long_bands[header.rate_index];
        if (!granule.window_switching) {
            const auto first = std::min<std::size_t>(granule.region0_count + 1uz, layer3::long_band_count);
            const auto second = std::min<std::size_t>(granule.region0_count + granule.region1_count + 2uz,
                                                      layer3::long_band_count);
            return {.first_end = bands[first], .second_end = bands[second]};
        }
        if (granule.mixed()) {
            return {
                .first_end = 36,
                .second_end = layer3::granule_lines,
            };
        }
        if (granule.short_blocks()) {
            return {
                .first_end = 3U * layer3::short_bands[header.rate_index][3],
                .second_end = layer3::granule_lines,
            };
        }

        return {
            .first_end = bands[8],
            .second_end = layer3::granule_lines,
        };
    }

    auto layer3::lsf_slen(std::uint32_t scalefac_compress, bool intensity) noexcept -> layer3::slen_choice {
        const auto narrow = [](std::uint32_t a, std::uint32_t b, std::uint32_t c,
                               std::uint32_t d) -> std::array<std::uint8_t, 4> {
            return {
                static_cast<std::uint8_t>(a),
                static_cast<std::uint8_t>(b),
                static_cast<std::uint8_t>(c),
                static_cast<std::uint8_t>(d),
            };
        };
        if (!intensity) {
            const auto value = scalefac_compress;
            if (value < 400) {
                return {.slen = narrow((value >> 4) / 5, (value >> 4) % 5, (value & 15) >> 2, value & 3)};
            }
            if (value < 500) {
                const auto rest = value - 400;
                return {.slen = narrow((rest >> 2) / 5, (rest >> 2) % 5, rest & 3, 0), .partition = 1};
            }

            const auto rest = value - 500;
            return {.slen = narrow(rest / 3, rest % 3, 0, 0), .partition = 2, .preflag = true};
        }

        const auto value = scalefac_compress >> 1;
        if (value < 180) {
            return {.slen = narrow(value / 36, (value % 36) / 6, (value % 36) % 6, 0), .partition = 3};
        }
        if (value < 244) {
            const auto rest = value - 180;
            return {.slen = narrow((rest & 63) >> 4, (rest & 15) >> 2, rest & 3, 0), .partition = 4};
        }

        const auto rest = value - 244;
        return {.slen = narrow(rest / 3, rest % 3, 0, 0), .partition = 5};
    }

    auto layer3::transforms() noexcept -> const layer3::transform_tables& {
        static const auto made = make_transforms();
        return made;
    }
} // namespace rei::media
