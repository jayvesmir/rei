#pragma once

#include <variant>

#include "rei/media/image/avif.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/jpeg.hpp"
#include "rei/media/image/png.hpp"

namespace rei::media {
    using image_decoder = media::basic_image_decoder<media::png, media::jpeg, media::avif>;
    using encoding = std::variant<media::png, media::jpeg, media::avif>;
} // namespace rei::media
