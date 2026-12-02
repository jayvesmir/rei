#!/bin/sh
set -eu

cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

encode="ffmpeg -hide_banner -loglevel error -y"

$encode -f lavfi -i "testsrc2=size=176x144:rate=10:duration=2.4" \
    -vf "format=yuv420p" \
    -c:v libaom-av1 -cpu-used 8 -crf 50 -g 8 -keyint_min 8 \
    av1_8bit.mp4

$encode -f lavfi -i "testsrc2=size=192x136:rate=10:duration=2.4" \
    -vf "setparams=range=pc:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p10le" \
    -c:v libaom-av1 -cpu-used 8 -crf 50 -g 8 -keyint_min 8 \
    -movflags +faststart+write_colr \
    av1_10bit.mp4

$encode -f lavfi -i "testsrc2=size=192x128:rate=30000/1001:duration=0.8" \
    -f lavfi -i "sine=frequency=440:duration=0.8" \
    -vf "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p" \
    -c:v libx264 -preset veryfast -crf 40 -g 8 -keyint_min 8 -sc_threshold 0 -bf 2 \
    -c:a aac -b:a 24k \
    -movflags +write_colr \
    "$scratch/h264.mp4"
$encode -display_rotation:v:0 90 -i "$scratch/h264.mp4" -map 0:a -map 0:v -c copy -movflags +write_colr h264_bframes.mp4

$encode -f lavfi -i "testsrc2=size=192x128:rate=25:duration=0.96" \
    -vf "setparams=range=tv:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc,format=yuv420p10le" \
    -c:v libx265 -preset fast -crf 40 \
    -x265-params "log-level=error:keyint=8:min-keyint=8:scenecut=0:bframes=3:open-gop=0" \
    -tag:v hvc1 -movflags +negative_cts_offsets+write_colr \
    h265_10bit.mp4

for name in av1_8bit av1_10bit h264_bframes h265_10bit; do
    ffprobe -v error -select_streams v:0 -show_entries packet=size,pts,dts,duration,flags \
        -of compact=p=0 "$name.mp4" > "$scratch/probe"
    ffmpeg -hide_banner -loglevel error -i "$name.mp4" -map 0:v:0 -c copy -f framecrc - > "$scratch/framecrc"
    awk '/^#extradata/ { sub(/^0x/, "", $4); print $3 + 0, $4 }' "$scratch/framecrc" > "$name.config"
    awk -F', *' '/^0,/ { sub(/^0x/, "", $6); print $6 }' "$scratch/framecrc" > "$scratch/checksums"
    paste -d '|' "$scratch/probe" "$scratch/checksums" |
        awk -F'|' '{
            for (i = 1; i < NF; i++) { split($i, field, "="); value[field[1]] = field[2] }
            printf "%s %s %s %s %d %s\n", value["size"], value["pts"], value["dts"], value["duration"],
                substr(value["flags"], 1, 1) == "K", $NF
        }' > "$name.packets"
    $encode -noautorotate -i "$name.mp4" -map 0:v:0 -fps_mode passthrough \
        -f framemd5 "$name.framemd5"
done
