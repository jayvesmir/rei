#pragma once

#include "rei/media/audio/aac.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/flac.hpp"
#include "rei/media/audio/mp3.hpp"
#include "rei/media/audio/ogg.hpp"
#include "rei/media/audio/opus.hpp"
#include "rei/media/audio/pcm.hpp"
#include "rei/media/audio/wav.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media {
    using demuxer =
        media::basic_demuxer<media::mp4, media::matroska, media::wav, media::flac, media::ogg, media::mp3>;
    using audio_decoder =
        media::basic_audio_decoder<media::pcm, media::flac, media::aac, media::opus, media::mp3>;
    using audio = media::basic_audio<media::demuxer, media::audio_decoder>;

    template <media::encoding_audio_codec CodecType, media::writable_container ContainerType>
    using audio_writer =
        media::basic_audio_writer<media::basic_muxer<ContainerType>, media::basic_audio_encoder<CodecType>>;
} // namespace rei::media
