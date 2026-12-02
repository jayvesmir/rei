#!/usr/bin/env python3
import subprocess
import sys
import tempfile

SEQUENCE_HEADER = 1
TEMPORAL_DELIMITER = 2
FRAME_HEADER = 3
FRAME = 6

KEY = 0
INTER = 1

WIDTH = 64
HEIGHT = 64
ORDER_HINT_BITS = 5
EVERY_ENTRY = 0xFF
TILE_DATA = bytes(48)


def packed(fields, trailing):
    bits = []
    for _, value, width in fields:
        bits += [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]
    if trailing:
        bits.append(1)
    bits += [0] * (-len(bits) % 8)

    return bytes(
        sum(bit << (7 - place) for place, bit in enumerate(bits[start : start + 8]))
        for start in range(0, len(bits), 8)
    )


def leb128(value):
    encoded = bytearray()
    while True:
        encoded.append((value & 0x7F) | (0x80 if value >> 7 else 0))
        value >>= 7
        if not value:
            return bytes(encoded)


def obu(kind, payload=b""):
    has_size_field = 0x02
    return bytes([(kind << 3) | has_size_field]) + leb128(len(payload)) + payload


def sequence_header():
    fields = [
        ("seq_profile", 0, 3),
        ("still_picture", 0, 1),
        ("reduced_still_picture_header", 0, 1),
        ("timing_info_present_flag", 0, 1),
        ("initial_display_delay_present_flag", 0, 1),
        ("operating_points_cnt_minus_1", 0, 5),
        ("operating_point_idc[0]", 0, 12),
        ("seq_level_idx[0]", 4, 5),
        ("frame_width_bits_minus_1", 7, 4),
        ("frame_height_bits_minus_1", 7, 4),
        ("max_frame_width_minus_1", WIDTH - 1, 8),
        ("max_frame_height_minus_1", HEIGHT - 1, 8),
        ("frame_id_numbers_present_flag", 0, 1),
        ("use_128x128_superblock", 0, 1),
        ("enable_filter_intra", 0, 1),
        ("enable_intra_edge_filter", 0, 1),
        ("enable_interintra_compound", 0, 1),
        ("enable_masked_compound", 0, 1),
        ("enable_warped_motion", 0, 1),
        ("enable_dual_filter", 0, 1),
        ("enable_order_hint", 1, 1),
        ("enable_jnt_comp", 0, 1),
        ("enable_ref_frame_mvs", 0, 1),
        ("seq_choose_screen_content_tools", 0, 1),
        ("seq_force_screen_content_tools", 0, 1),
        ("order_hint_bits_minus_1", ORDER_HINT_BITS - 1, 3),
        ("enable_superres", 0, 1),
        ("enable_cdef", 0, 1),
        ("enable_restoration", 0, 1),
        ("high_bitdepth", 0, 1),
        ("mono_chrome", 0, 1),
        ("color_description_present_flag", 0, 1),
        ("color_range", 0, 1),
        ("chroma_sample_position", 0, 2),
        ("separate_uv_delta_q", 0, 1),
        ("film_grain_params_present", 0, 1),
    ]

    return obu(SEQUENCE_HEADER, packed(fields, trailing=True))


def frame(kind, order_hint, shown=True, refreshed=EVERY_ENTRY, references=()):
    shown_key = kind == KEY and shown
    fields = [
        ("show_existing_frame", 0, 1),
        ("frame_type", kind, 2),
        ("show_frame", int(shown), 1),
    ]
    if not shown:
        fields.append(("showable_frame", 1, 1))
    if not shown_key:
        fields.append(("error_resilient_mode", 0, 1))
    fields += [
        ("disable_cdf_update", 1, 1),
        ("frame_size_override_flag", 0, 1),
        ("order_hint", order_hint, ORDER_HINT_BITS),
    ]
    if kind == INTER:
        fields.append(("primary_ref_frame", 7, 3))
    if not shown_key:
        fields.append(("refresh_frame_flags", refreshed, 8))
    if kind == INTER:
        fields.append(("frame_refs_short_signaling", 0, 1))
        fields += [(f"ref_frame_idx[{name}]", entry, 3) for name, entry in enumerate(references)]
    fields.append(("render_and_frame_size_different", 0, 1))
    if kind == INTER:
        fields += [
            ("allow_high_precision_mv", 0, 1),
            ("is_filter_switchable", 1, 1),
            ("is_motion_mode_switchable", 0, 1),
        ]
    fields += [
        ("uniform_tile_spacing_flag", 1, 1),
        ("base_q_idx", 100 + order_hint, 8),
        ("delta_q_y_dc.delta_coded", 0, 1),
        ("delta_q_u_dc.delta_coded", 0, 1),
        ("delta_q_u_ac.delta_coded", 0, 1),
        ("using_qmatrix", 0, 1),
        ("segmentation_enabled", 0, 1),
        ("delta_q_present", 0, 1),
        ("loop_filter_level[0]", 0, 6),
        ("loop_filter_level[1]", 0, 6),
        ("loop_filter_sharpness", 0, 3),
        ("loop_filter_delta_enabled", 0, 1),
        ("tx_mode_select", 1, 1),
    ]
    if kind == INTER:
        fields.append(("reference_select", 0, 1))
    fields.append(("reduced_tx_set", 0, 1))
    if kind == INTER:
        fields += [(f"is_global[{name}]", 0, 1) for name in range(1, 8)]

    return obu(FRAME, packed(fields, trailing=False) + TILE_DATA)


def show_existing(entry):
    fields = [
        ("show_existing_frame", 1, 1),
        ("frame_to_show_map_idx", entry, 3),
    ]

    return obu(FRAME_HEADER, packed(fields, trailing=True))


def hidden_key():
    return [
        sequence_header() + frame(KEY, 0),
        frame(INTER, 1, refreshed=0x02, references=[0, 0, 0, 0, 0, 0, 0]),
        frame(INTER, 2, refreshed=0x04, references=[1, 0, 0, 0, 0, 0, 0]),
        frame(KEY, 6, shown=False, refreshed=0x10)
        + frame(INTER, 3, refreshed=0x08, references=[2, 1, 0, 0, 4, 4, 4]),
        frame(INTER, 4, refreshed=0x20, references=[3, 2, 1, 0, 4, 4, 4]),
        frame(INTER, 5, refreshed=0x02, references=[5, 3, 2, 0, 4, 4, 4]),
        show_existing(4),
        frame(INTER, 7, refreshed=0x02, references=[4, 4, 4, 4, 4, 4, 4]),
        frame(INTER, 8, refreshed=0x04, references=[1, 4, 4, 4, 4, 4, 4]),
    ]


def lost_key():
    return [
        sequence_header() + frame(KEY, 0),
        frame(INTER, 1, refreshed=0x02, references=[0, 0, 0, 0, 0, 0, 0]),
        frame(KEY, 6, shown=False, refreshed=0x10)
        + frame(INTER, 2, refreshed=0x04, references=[1, 0, 0, 0, 4, 4, 4]),
        frame(INTER, 3, refreshed=0x10, references=[2, 1, 0, 0, 4, 4, 4]),
        show_existing(4),
        frame(INTER, 4, refreshed=0x20, references=[4, 2, 1, 0, 0, 0, 0]),
        sequence_header() + frame(KEY, 9),
        frame(INTER, 10, refreshed=0x02, references=[0, 0, 0, 0, 0, 0, 0]),
    ]


CLIPS = {
    "av1_hidden_key": hidden_key,
    "av1_lost_key": lost_key,
}


def main():
    name = sys.argv[1]
    with tempfile.NamedTemporaryFile(suffix=".obu") as stream:
        for packet in CLIPS[name]():
            stream.write(obu(TEMPORAL_DELIMITER) + packet)
        stream.flush()

        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-r", "10", "-f", "obu", "-i", stream.name]
            + ["-c", "copy", f"{name}.mp4"],
            check=True,
        )


main()
