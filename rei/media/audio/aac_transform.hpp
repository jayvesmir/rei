#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rei::media::detail {
    class aac_fft {
      private:
        struct stage {
            std::size_t radix;
            std::size_t length;
            std::size_t twiddles;
        };

        std::size_t m_size;
        std::vector<aac_fft::stage> m_stages;
        std::vector<std::complex<float>> m_twiddles;

      public:
        explicit aac_fft(std::size_t size);

        auto transform(std::span<std::complex<float>> data, std::span<std::complex<float>> scratch) const
            -> void;
    };

    class aac_mdct {
      private:
        std::size_t m_length;
        detail::aac_fft m_fft;
        std::vector<std::complex<float>> m_before;
        std::vector<std::complex<float>> m_after;
        std::vector<std::complex<float>> m_data;
        std::vector<std::complex<float>> m_scratch;
        std::vector<float> m_folded;

        auto _dct_iv(std::span<const float> input, std::span<float> output) -> void;

      public:
        aac_mdct(std::size_t length, double scale);

        auto inverse(std::span<const float> coefficients, std::span<float> samples) -> void;
        auto forward(std::span<const float> samples, std::span<float> coefficients) -> void;
    };

    [[nodiscard]] auto aac_window(std::size_t length, std::uint8_t shape) -> std::span<const float>;
} // namespace rei::media::detail
