import rei.ml.backend.gpu.kernels.pictures;

[vk::constant_id(0)] const uint rows = 1u;
[vk::constant_id(1)] const uint columns = 1u;

struct sizes {
    uint count;
    uint row;
    uint taps;
    uint line;
    uint together;
    uint pictures;
    uint height;
    uint width;
    uint inputs;
    uint large_height;
    uint large_width;
    uint stride_down;
    uint stride_across;
    uint padding_down;
    uint padding_across;
    uint dilation_down;
    uint dilation_across;
    operand source;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<WORD> source;
RWStructuredBuffer<WORD> result;

static const uint burst = 8u;

[shader("compute")]
[numthreads(64, 1, 1)]
void unfold(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const uint positions = pushed.height * pushed.width;
    const uint bursts = pushed.line / burst;
    const uint line = index / bursts;
    const uint first = (index - line * bursts) * burst;
    const uint tap = line % pushed.taps;
    uint picture = line / pushed.taps * pushed.together + first / positions;
    uint position = first % positions;

    const uint input = tap / (rows * columns);
    const uint held_input = min(input, pushed.inputs - 1u);
    const uint down = tap / columns % rows * pushed.dilation_down - pushed.padding_down;
    const uint across = tap % columns * pushed.dilation_across - pushed.padding_across;
    const uint plane = pushed.source.offset + held_input * pushed.source.channel;

    WORD found[burst];
    [unroll]
    for (uint i = 0u; i < burst; i++) {
        const uint from_row = position / pushed.width * pushed.stride_down + down;
        const uint from_column = position % pushed.width * pushed.stride_across + across;
        const uint held_picture = min(picture, pushed.pictures - 1u);
        const uint held_row = min(from_row, pushed.large_height - 1u);
        const uint held_column = min(from_column, pushed.large_width - 1u);
        const uint at = plane + held_picture * pushed.source.batch + held_row * pushed.source.row + held_column * pushed.source.column;
        const bool is_held = input == held_input && picture == held_picture && from_row == held_row && from_column == held_column;
        const WORD read = source[at];
        found[i] = is_held ? read : WORD(0);

        position++;
        if (position == positions) {
            position = 0u;
            picture++;
        }
    }
    [unroll]
    for (uint i = 0u; i < burst; i++) {
        result[index * burst + i] = found[i];
    }
}
