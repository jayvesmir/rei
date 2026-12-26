module winograd;

public enum transform : uint {
    pictures,
    slopes,
    weights,
}

public static const uint most_points = 6u;
public static const uint channels_of_a_group = 16u;
public static const uint tiles_of_a_group = 4u;

static const float root = 1.4142135623730951;

// Winograd's minimal filtering for convolutions, by A. Lavin and S. Gray ("Fast Algorithms for Convolutional
// Neural Networks", 2015, https://arxiv.org/abs/1509.09308); its points 0, +-1/sqrt(2), +-sqrt(2) and infinity
// are adapted from ncnn (https://github.com/Tencent/ncnn, Copyright 2019 Tencent, 3-clause BSD license).
static const float factors_of_four[3][most_points][most_points] = {
    {
        { 1.0, 0.0, -2.5, 0.0, 1.0, 0.0 },
        { 0.0, root * 2.0 / 3.0, 4.0 / 3.0, -root / 3.0, -2.0 / 3.0, 0.0 },
        { 0.0, -root * 2.0 / 3.0, 4.0 / 3.0, root / 3.0, -2.0 / 3.0, 0.0 },
        { 0.0, -root / 12.0, -1.0 / 12.0, root / 6.0, 1.0 / 6.0, 0.0 },
        { 0.0, root / 12.0, -1.0 / 12.0, -root / 6.0, 1.0 / 6.0, 0.0 },
        { 0.0, 1.0, 0.0, -2.5, 0.0, 1.0 },
    },
    {
        { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
        { 1.0, root / 2.0, 0.5, root / 4.0, 0.0, 0.0 },
        { 1.0, -root / 2.0, 0.5, -root / 4.0, 0.0, 0.0 },
        { 1.0, root, 2.0, 2.0 * root, 0.0, 0.0 },
        { 1.0, -root, 2.0, -2.0 * root, 0.0, 0.0 },
        { 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 },
    },
    {
        { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
        { 1.0, root / 2.0, 0.5, 0.0, 0.0, 0.0 },
        { 1.0, -root / 2.0, 0.5, 0.0, 0.0, 0.0 },
        { 1.0, root, 2.0, 0.0, 0.0, 0.0 },
        { 1.0, -root, 2.0, 0.0, 0.0, 0.0 },
        { 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 },
    },
};

static const float factors_of_two[3][4][4] = {
    {
        { 1.0, 0.0, -1.0, 0.0 },
        { 0.0, 0.5, 0.5, 0.0 },
        { 0.0, -0.5, 0.5, 0.0 },
        { 0.0, -1.0, 0.0, 1.0 },
    },
    {
        { 1.0, 0.0, 0.0, 0.0 },
        { 1.0, 1.0, 0.0, 0.0 },
        { 1.0, -1.0, 0.0, 0.0 },
        { 0.0, 1.0, 0.0, 0.0 },
    },
    {
        { 1.0, 0.0, 0.0, 0.0 },
        { 1.0, 1.0, 1.0, 0.0 },
        { 1.0, -1.0, 1.0, 0.0 },
        { 0.0, 0.0, 1.0, 0.0 },
    },
};

public struct origin {
    public uint picture;
    public uint row;
    public uint column;
}

public origin origin_of(uint number, uint tile, uint down, uint across) {
    const uint line = number / across;
    const uint picture = line / down;
    return { picture, (line - picture * down) * tile, (number - line * across) * tile };
}

[ForceInline]
public uint held_together(uint tiles) {
#if defined(HELD_TOGETHER)
    return (tiles - 1u) / HELD_TOGETHER * HELD_TOGETHER + HELD_TOGETHER;
#else
    return tiles;
#endif
}

public uint held_at(uint point, uint place, uint channel, uint tiles, uint channels) {
    return (point * tiles + place) * channels + channel;
}

public uint window_bit(uint tile, uint row, uint column) {
    return 1u << (row * tile + column);
}

public float factor(transform chosen, uint tile, uint point, uint at) {
    return tile == 2u ? factors_of_two[uint(chosen)][point][at] : factors_of_four[uint(chosen)][point][at];
}
