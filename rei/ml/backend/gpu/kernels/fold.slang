[vk::constant_id(0)] const uint rows = 1u;
[vk::constant_id(1)] const uint columns = 1u;
[vk::constant_id(2)] const uint stride_down = 1u;
[vk::constant_id(3)] const uint stride_across = 1u;

struct sizes {
    uint count;
    uint row;
    uint source;
    uint result;
    uint taps;
    uint line;
    uint together;
    uint height;
    uint width;
    uint inputs;
    uint large_height;
    uint large_width;
    uint padding_down;
    uint padding_across;
    uint dilation_down;
    uint dilation_across;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> source;
RWStructuredBuffer<float> result;

static const uint burst = 8u;

[shader("compute")]
[numthreads(64, 1, 1)]
void fold(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const uint bursts = (pushed.large_width - 1u) / burst + 1u;
    const uint line = index / bursts;
    const uint begin = (index - line * bursts) * burst;
    const uint plane = line / pushed.large_height;
    const uint row = line - plane * pushed.large_height;
    const uint picture = plane / pushed.inputs;
    const uint input = plane - picture * pushed.inputs;

    const uint sheet = picture / pushed.together;
    const uint before = (picture - sheet * pushed.together) * pushed.height * pushed.width;
    const uint first = pushed.source + (sheet * pushed.taps + input * rows * columns) * pushed.line + before;

    float totals[burst];
    [unroll]
    for (uint k = 0u; k < burst; k++) {
        totals[k] = 0.0;
    }
    [unroll]
    for (uint i = 0u; i < rows; i++) {
        const uint down = row + pushed.padding_down - i * pushed.dilation_down;
        const uint from_row = down / stride_down;
        if (from_row >= pushed.height || from_row * stride_down != down) {
            continue;
        }

        [unroll]
        for (uint j = 0u; j < columns; j++) {
            const uint from = first + (i * columns + j) * pushed.line + from_row * pushed.width;
            [unroll]
            for (uint k = 0u; k < burst; k++) {
                const uint across = begin + k + pushed.padding_across - j * pushed.dilation_across;
                const uint from_column = across / stride_across;
                if (from_column < pushed.width && from_column * stride_across == across) {
                    totals[k] += source[from + from_column];
                }
            }
        }
    }

    const uint onto = pushed.result + line * pushed.large_width + begin;
    [unroll]
    for (uint k = 0u; k < burst; k++) {
        if (begin + k < pushed.large_width) {
            result[onto + k] = totals[k];
        }
    }
}
