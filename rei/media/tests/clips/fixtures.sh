#!/bin/sh
set -eu

cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

encode="ffmpeg -hide_banner -loglevel error -y"

make_clip() {
    case "$1" in
    av1_8bit.mp4)
        $encode -f lavfi -i "testsrc2=size=176x144:rate=10:duration=2.4" \
            -vf "format=yuv420p" \
            -c:v libaom-av1 -cpu-used 8 -crf 50 -g 8 -keyint_min 8 \
            av1_8bit.mp4
        ;;
    av1_10bit.mp4)
        $encode -f lavfi -i "testsrc2=size=192x136:rate=10:duration=2.4" \
            -vf "setparams=range=pc:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p10le" \
            -c:v libaom-av1 -cpu-used 8 -crf 50 -g 8 -keyint_min 8 \
            -movflags +faststart+write_colr \
            av1_10bit.mp4
        ;;
    av1_odd.mp4)
        $encode -f lavfi -i "testsrc2=size=116x68:rate=10:duration=2.4" \
            -vf "format=yuv420p" \
            -c:v libaom-av1 -cpu-used 8 -crf 50 -g 8 -keyint_min 8 \
            av1_odd.mp4
        ;;
    av1_tools.mp4)
        $encode -f lavfi -i "testsrc2=size=256x144:rate=10:duration=0.8" \
            -vf "format=yuv420p" \
            -c:v libaom-av1 -cpu-used 4 -crf 45 -g 8 -keyint_min 8 \
            -tile-columns 1 -tile-rows 1 -aq-mode 1 -enable-restoration 1 \
            -aom-params "sb-size=128:num-tile-groups=2:enable-qm=1:enable-chroma-deltaq=1:deltaq-mode=1:delta-lf-mode=1" \
            "$scratch/tiles.mp4"
        $encode -f lavfi -i "testsrc2=size=256x144:rate=10:duration=1.2" \
            -vf "format=yuv420p" \
            -c:v libsvtav1 -preset 8 -crf 50 -g 8 \
            -svtav1-params "superres-mode=1:superres-denom=12:superres-kf-denom=10:irefresh-type=1:aq-mode=1:enable-restoration=1" \
            "$scratch/superres.mp4" 2>/dev/null
        $encode -f lavfi -i "testsrc2=size=512x144:rate=10:duration=0.8" \
            -vf "crop=256:144:x=t*80:y=0,format=yuv420p" \
            -c:v libaom-av1 -cpu-used 4 -crf 45 -g 8 -keyint_min 8 -enable-global-motion 1 \
            -aom-params "error-resilient=1:tune-content=screen:timing-info=model" \
            "$scratch/resilient.mp4"
        printf "file '%s'\n" "$scratch/tiles.mp4" "$scratch/superres.mp4" "$scratch/resilient.mp4" > "$scratch/parts"
        $encode -f concat -safe 0 -i "$scratch/parts" -c copy av1_tools.mp4
        ;;
    av1_hidden_key.mp4 | av1_lost_key.mp4)
        python3 handwritten.py "${1%.mp4}"
        ;;
    h264_bframes.mp4)
        $encode -f lavfi -i "testsrc2=size=192x128:rate=30000/1001:duration=0.8" \
            -f lavfi -i "sine=frequency=440:duration=0.8" \
            -vf "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p" \
            -c:v libx264 -preset veryfast -crf 40 -g 8 -keyint_min 8 -sc_threshold 0 -bf 2 \
            -c:a aac -b:a 24k \
            -movflags +write_colr \
            "$scratch/h264.mp4"
        $encode -display_rotation:v:0 90 -i "$scratch/h264.mp4" -map 0:a -map 0:v -c copy -movflags +write_colr \
            h264_bframes.mp4
        ;;
    h264_fragmented.mp4)
        $encode -i h264_bframes.mp4 -map 0 -c copy -movflags +frag_keyframe+delay_moov+write_colr h264_fragmented.mp4
        ;;
    h265_fragmented.mp4)
        gst-launch-1.0 -q filesrc location=h265_10bit.mp4 ! qtdemux ! h265parse ! mp4mux fragment-duration=300 ! \
            filesink location=h265_fragmented.mp4
        ;;
    h264_cropped.mp4)
        $encode -f lavfi -i "testsrc2=size=320x180:rate=30:duration=0.4" \
            -vf "format=yuv420p" \
            -c:v libx264 -preset veryfast -crf 30 -g 4 -keyint_min 4 -sc_threshold 0 -bf 2 \
            h264_cropped.mp4
        ;;
    h264_tools.mp4)
        $encode -f lavfi -i "testsrc2=size=176x112:rate=25:duration=0.4" \
            -vf "format=yuv420p" \
            -c:v libx264 -preset fast -crf 38 -g 4 -keyint_min 4 -sc_threshold 0 -bf 0 \
            -x264-params "slices=3:cabac=0:ref=3:weightp=2:cqm4iy=$(seq -s, 8 2 38):cqm8p=$(awk 'BEGIN { for (i = 0; i < 64; i++) printf "%s%d", i ? "," : "", 10 + (i % 13) * 3 }')" \
            h264_tools.mp4
        ;;
    h264_open.mp4)
        $encode -f lavfi -i "testsrc2=size=176x112:rate=25:duration=1" \
            -vf "format=yuv420p" \
            -c:v libx264 -preset medium -crf 38 \
            -x264-params "open-gop=1:keyint=10:min-keyint=10:scenecut=0:bframes=3" \
            h264_open.mp4
        ;;
    h265_10bit.mp4)
        $encode -f lavfi -i "testsrc2=size=192x128:rate=25:duration=0.96" \
            -vf "setparams=range=tv:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc,format=yuv420p10le" \
            -c:v libx265 -preset fast -crf 40 \
            -x265-params "log-level=error:keyint=8:min-keyint=8:scenecut=0:bframes=3:open-gop=0" \
            -tag:v hvc1 -movflags +negative_cts_offsets+write_colr \
            h265_10bit.mp4
        ;;
    h265_tools.mp4)
        $encode -f lavfi -i "testsrc2=size=176x112:rate=25:duration=1" \
            -vf "format=yuv420p" \
            -c:v libx265 -preset fast -crf 34 \
            -x265-params "log-level=error:keyint=10:min-keyint=10:scenecut=0:open-gop=1:bframes=3:b-pyramid=1:ref=4:slices=2:scaling-list=default:weightp=1" \
            -tag:v hvc1 h265_tools.mp4
        ;;
    av1_cues_last.mkv)
        $encode -i av1_8bit.mp4 -c copy av1_cues_last.mkv
        ;;
    av1_cues_first.webm)
        $encode -i av1_10bit.mp4 -c copy -cues_to_front 1 av1_cues_first.webm
        ;;
    av1_live.webm)
        gst-launch-1.0 -q filesrc location=av1_odd.mp4 ! qtdemux ! av1parse ! rtpgstpay ! rtpgstdepay ! \
            capssetter caps="video/x-av1,framerate=(fraction)0/1" ! webmmux streamable=true ! fdsink > av1_live.webm
        ;;
    av1_groups.mkv)
        gst-launch-1.0 -q filesrc location=av1_tools.mp4 ! qtdemux ! av1parse ! \
            matroskamux version=1 timecodescale=100000 ! filesink location=av1_groups.mkv
        ;;
    h264_interleaved.mkv)
        $encode -i h264_bframes.mp4 -map 0 -c copy h264_interleaved.mkv
        ;;
    h265_pq.mkv)
        $encode -i h265_10bit.mp4 -c copy h265_pq.mkv
        ;;
    esac
}

describe() {
    stem=${1%.*}
    ffprobe -v error -fflags +nofillin -select_streams v:0 -show_entries packet=size,pts,dts,duration,flags \
        -of compact=p=0 "$1" > "$scratch/probe"
    ffmpeg -hide_banner -loglevel error -i "$1" -map 0:v:0 -c copy -f framecrc - > "$scratch/framecrc"
    awk '/^#extradata/ { sub(/^0x/, "", $4); print $3 + 0, $4 }' "$scratch/framecrc" > "$stem.config"
    awk -F', *' '/^0,/ { sub(/^0x/, "", $6); print $6 }' "$scratch/framecrc" > "$scratch/checksums"
    paste -d '|' "$scratch/probe" "$scratch/checksums" |
        awk -F'|' '{
            for (i = 1; i < NF; i++) { split($i, field, "="); value[field[1]] = field[2] }
            printf "%s %s %s %s %d %s\n", value["size"], value["pts"], value["dts"], value["duration"],
                substr(value["flags"], 1, 1) == "K", $NF
        }' > "$stem.packets"
    case "$1" in
    *_fragmented.mp4) ;;
    *.mp4)
        $encode -noautorotate -i "$1" -map 0:v:0 -fps_mode passthrough -f framemd5 "$stem.framemd5"
        ;;
    esac
}

trace() {
    ffmpeg -hide_banner -loglevel trace -i "$1" -map 0:v:0 -c copy -bsf:v trace_headers -f null - 2>&1 |
        sed -n 's/^\[trace_headers @ 0x[0-9a-f]*\] //p' |
        awk '
            BEGIN {
                split("sequence_header temporal_delimiter frame_header tile_group metadata frame " \
                    "redundant_frame_header tile_list", types, " ")
                types[15] = "padding"
                split("obu_forbidden_bit obu_type obu_extension_flag obu_has_size_field obu_reserved_1bit " \
                    "obu_size temporal_id spatial_id extension_header_reserved_3bits trailing_one_bit " \
                    "trailing_zero_bit zero_bit", names, " ")
                for (i in names) skipped[names[i]] = 1
            }
            /^Extradata$/ { print "extradata"; next }
            /^Packet: / { print "packet", $2; next }
            /^Frame [0-9]+: / {
                split($14, tiles, /[x.]/)
                print "size", $4, "upscaled", $6, "render", $8, "tile_rows", tiles[1], "tile_columns", tiles[2]
                next
            }
            $1 ~ /^[0-9]+$/ && $(NF - 1) == "=" {
                if ($2 == "obu_type") print "obu", ($NF in types) ? types[$NF] : "reserved"
                if (!($2 in skipped)) print $2, $NF
            }
        ' > "${1%.*}.headers"
}

trace_nal() {
    ffmpeg -hide_banner -loglevel trace -i "$1" -map 0:v:0 -c copy -bsf:v trace_headers -f null - 2>&1 |
        sed -n 's/^\[trace_headers @ 0x[0-9a-f]*\] //p' |
        awk '
            BEGIN {
                units["Video Parameter Set"] = "vps"
                units["Sequence Parameter Set"] = "sps"
                units["Picture Parameter Set"] = "pps"
                units["Slice Header"] = "slice"
                units["Slice Segment Header"] = "slice"
                split("forbidden_zero_bit rbsp_stop_one_bit rbsp_alignment_zero_bit cabac_alignment_one_bit " \
                    "alignment_bit_equal_to_one alignment_bit_equal_to_zero", names, " ")
                for (i in names) skipped[names[i]] = 1
            }
            /^Extradata$/ { print "extradata"; next }
            /^Packet: / { print "packet", $2; next }
            $1 !~ /^[0-9]+$/ && !/^nal_unit_type: / && !/ left at end of / {
                unit = ($0 in units) ? units[$0] : "other"
                print "unit", unit
                next
            }
            $1 ~ /^[0-9]+$/ && $(NF - 1) == "=" && unit != "other" && !($2 in skipped) { print $2, $NF }
        ' > "${1%.*}.headers"
}

if [ "${1:-}" = "pack" ]; then
    ls | grep -E '\.(config|framemd5|headers|mkv|mp4|packets|webm)$' | LC_ALL=C sort > "$scratch/names"
    tar --owner=0 --group=0 --numeric-owner --mode=644 --mtime='2026-01-01 00:00:00Z' -cf - -T "$scratch/names" |
        gzip -n -9 > "${2:-video-clips.tar.gz}"
    sha256sum "${2:-video-clips.tar.gz}"
    exit 0
fi

if [ $# -eq 0 ]; then
    set -- av1_8bit.mp4 av1_10bit.mp4 av1_odd.mp4 av1_tools.mp4 av1_hidden_key.mp4 av1_lost_key.mp4 \
        h264_bframes.mp4 h264_tools.mp4 h264_open.mp4 h264_cropped.mp4 h265_10bit.mp4 h265_tools.mp4 av1_cues_last.mkv av1_cues_first.webm av1_live.webm av1_groups.mkv \
        h264_interleaved.mkv h265_pq.mkv h264_fragmented.mp4 h265_fragmented.mp4
fi

for name in "$@"; do
    if [ ! -e "$name" ]; then
        make_clip "$name"
    fi

    case "$name" in
    av1_hidden_key.mp4 | av1_lost_key.mp4)
        trace "$name"
        ;;
    av1_*.mp4)
        describe "$name"
        trace "$name"
        ;;
    *_fragmented.mp4)
        describe "$name"
        ;;
    h264_*.mp4 | h265_*.mp4)
        describe "$name"
        trace_nal "$name"
        ;;
    *)
        describe "$name"
        ;;
    esac
done
