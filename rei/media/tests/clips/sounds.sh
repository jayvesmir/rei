#!/bin/sh
set -eu

cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

encode="ffmpeg -hide_banner -loglevel error -y"

if [ "${1:-}" = "pack" ]; then
    ls | grep -E '^(aac|flac|matroska|mp3|mp4)_[a-z0-9_]*\.(aac|flac|m4a|mkv|mov|mp3|mp4|s16)$' | LC_ALL=C sort > "$scratch/names"
    tar --owner=0 --group=0 --numeric-owner --mode=644 --mtime='2026-01-01 00:00:00Z' -cf - -T "$scratch/names" |
        gzip -n -9 > "${2:-audio-clips.tar.gz}"
    sha256sum "${2:-audio-clips.tar.gz}"
    exit 0
fi

tone() {
    $encode -f lavfi -i "sine=frequency=$1:sample_rate=$2:duration=$3" \
        -f lavfi -i "anoisesrc=color=pink:amplitude=0.05:sample_rate=$2:duration=$3:seed=7" \
        -filter_complex "[0][1]amix=inputs=2:normalize=0,volume=0.8,pan=$4" "$scratch/$5.wav"
}

make_source() {
    $encode -f lavfi -i "aevalsrc=exprs='0.3*sin(2*PI*440*t)+0.1*sin(2*PI*3100*t)+0.7*lt(mod(t\,0.12)\,0.003)*(random(0)-0.5)|0.25*sin(2*PI*660*t)+0.08*sin(2*PI*5300*t)+0.6*lt(mod(t+0.05\,0.13)\,0.002)*(random(1)-0.5)':s=$1:d=$2" \
        -c:a pcm_s16le "$scratch/$3.wav"
}

reference() {
    $encode -c:a mp3float -i "$1.mp3" -f s16le -c:a pcm_s16le "$1.s16"
}

make_aac() {
    $encode -f lavfi -i "aevalsrc=exprs='0.35*sin(2*PI*440*t)+0.6*lt(mod(t\,0.11)\,0.004)*sin(2*PI*2300*t)+0.05*sin(2*PI*7000*t)|0.3*sin(2*PI*660*t+0.3)+0.5*lt(mod(t+0.05\,0.13)\,0.003)*sin(2*PI*1700*t)+0.08*sin(2*PI*9100*t)':s=44100:d=0.35" \
        -c:a aac -b:a 96k -f adts aac_stereo.aac
    $encode -flags2 +skip_manual -i aac_stereo.aac -f s16le -c:a pcm_s16le aac_stereo.s16
}

make_flac() {
    tone 440 44100 0.3 "stereo|c0=c0|c1=0.6*c0" stereo
    flac -s -f -5 -o flac_stereo16.flac "$scratch/stereo.wav"

    $encode -i "$scratch/stereo.wav" -ac 1 -ar 22050 -c:a pcm_u8 "$scratch/mono8.wav"
    flac -s -f -0 -o flac_mono8.flac "$scratch/mono8.wav"

    tone 220 48000 0.1 "5.1|c0=c0|c1=0.9*c0|c2=0.5*c0|c3=0.2*c0|c4=0.7*c0|c5=0.3*c0" surround
    $encode -i "$scratch/surround.wav" -c:a pcm_s24le "$scratch/surround24.wav"
    flac -s -f -8 -o flac_surround24.flac "$scratch/surround24.wav"

    tone 660 48000 0.05 "stereo|c0=c0|c1=-0.5*c0" wide
    $encode -i "$scratch/wide.wav" -f s32le -c:a pcm_s32le "$scratch/wide.raw"
    flac -s -f --force-raw-format --endian=little --sign=signed --channels=2 --bps=32 --sample-rate=48000 \
        -o flac_stereo32.flac "$scratch/wide.raw"

    tone 1000 96000 0.1 "stereo|c0=c0|c1=0.8*c0" high
    $encode -i "$scratch/high.wav" -c:a flac -sample_fmt s32 -compression_level 12 flac_ffmpeg24.flac
}

make_matroska() {
    $encode \
        -f lavfi -i "testsrc=size=16x16:rate=25:duration=0.4" \
        -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.4" \
        -map 0 -map 1 -map 1 -map 1 -map 1 -map 1 -map 1 -map 1 -map 1 -map 1 -map 1 \
        -c:v libx264 -pix_fmt yuv420p -g 4 -bf 0 \
        -c:a:0 libopus -b:a:0 24k \
        -c:a:1 aac -b:a:1 32k \
        -c:a:2 flac \
        -c:a:3 libmp3lame -b:a:3 32k \
        -c:a:4 ac3 -b:a:4 64k \
        -c:a:5 eac3 -b:a:5 64k \
        -c:a:6 pcm_s16le -ar:a:6 8000 \
        -c:a:7 alac -ar:a:7 8000 \
        -c:a:8 libvorbis -b:a:8 32k \
        -c:a:9 mp2 -b:a:9 32k -ar:a:9 16000 \
        -metadata:s:a:1 language=ger -metadata:s:a:1 title=Kommentar \
        matroska_ffmpeg.mkv

    mkvmerge -q -o matroska_mkvmerge.mkv matroska_ffmpeg.mkv
}

make_mp3() {
    make_source 44100 0.3 joint
    lame --quiet -t -m j -b 128 -p "$scratch/joint.wav" mp3_joint.mp3
    reference mp3_joint

    make_source 22050 0.3 mono
    lame --quiet -t -m m -V 4 "$scratch/mono.wav" mp3_mono.mp3
    reference mp3_mono

    make_source 8000 0.3 low
    lame --quiet -t -m s -b 16 "$scratch/low.wav" mp3_low.mp3
    reference mp3_low

    lame --quiet -m j -b 96 --tt "rei" --add-id3v2 "$scratch/joint.wav" mp3_tagged.mp3
    reference mp3_tagged

    make_source 44100 0.1 short
    lame --quiet -t --freeformat -b 400 "$scratch/short.wav" mp3_free.mp3
}

make_mp4() {
    tone="sine=frequency=440:sample_rate=48000:duration=0.1"
    picture="testsrc2=size=64x64:rate=25:duration=0.2"

    $encode -f lavfi -i "$tone" -ac 2 -c:a aac -b:a 64k mp4_aac.m4a
    $encode -f lavfi -i "$tone" -af "aformat=channel_layouts=hexagonal" -c:a aac -b:a 64k mp4_aac_program.m4a
    $encode -f lavfi -i "$tone" -ac 2 -c:a libopus -b:a 32k mp4_opus.mp4
    $encode -f lavfi -i "$tone" -ac 2 -c:a flac mp4_flac.mp4
    $encode -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.1" -ac 2 -c:a libmp3lame -b:a 64k mp4_mp3.mp4
    $encode -f lavfi -i "$tone" -ac 2 -c:a mp2 -b:a 64k mp4_mp2.mp4
    $encode -f lavfi -i "$tone" -af "aformat=channel_layouts=5.1(side)" -c:a ac3 -b:a 192k mp4_ac3.mp4
    $encode -f lavfi -i "$tone" -ac 2 -c:a eac3 -b:a 96k mp4_eac3.mp4
    $encode -f lavfi -i "$tone" -ac 2 -c:a alac mp4_alac.m4a
    $encode -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.05" -af "aformat=channel_layouts=5.1" \
        -c:a pcm_s24le mp4_ipcm.mp4
    $encode -f lavfi -i "sine=frequency=440:sample_rate=96000:duration=0.05" -c:a pcm_f32le mp4_fpcm.mp4

    $encode -f lavfi -i "$tone" -ac 2 -c:a pcm_s16le mp4_sowt.mov
    $encode -f lavfi -i "$tone" -ac 1 -c:a pcm_s24le mp4_in24.mov
    $encode -f lavfi -i "$tone" -ac 1 -c:a pcm_u8 mp4_raw.mov
    $encode -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.05" -af "aformat=channel_layouts=5.1" \
        -c:a pcm_s16le mp4_lpcm.mov
    $encode -f lavfi -i "$tone" -ac 2 -c:a aac -b:a 64k mp4_aac.mov

    $encode -f lavfi -i "$picture" -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=0.2" \
        -f lavfi -i "sine=frequency=660:sample_rate=48000:duration=0.2" \
        -map 0:v -map 1:a -map 2:a -c:v libx264 -pix_fmt yuv420p -preset ultrafast -c:a:0 aac -b:a:0 48k \
        -c:a:1 libopus -b:a:1 24k -metadata:s:a:0 language=eng -metadata:s:a:1 language=deu \
        -metadata:s:a:0 handler_name=Main -metadata:s:a:1 handler_name=Commentary -disposition:a:1 0 \
        mp4_picture_and_sound.mp4
    $encode -i mp4_picture_and_sound.mp4 -map 0 -c copy -movflags frag_keyframe+empty_moov+default_base_moof \
        mp4_fragments.mp4
    $encode -i mp4_picture_and_sound.mp4 -map 0 -c copy -movflags frag_keyframe+empty_moov+omit_tfhd_offset \
        -frag_duration 80000 mp4_fragments_in_a_row.mp4
    $encode -f lavfi -i "$tone" -ac 2 -c:a pcm_s16le -movflags frag_keyframe+empty_moov -frag_duration 40000 \
        mp4_pcm_fragments.mp4
}

if [ $# -eq 0 ]; then
    set -- aac flac matroska mp3 mp4
fi

for family in "$@"; do
    "make_$family"
done
