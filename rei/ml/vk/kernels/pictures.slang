module pictures;

public struct place {
    public uint corner;
    public float part;
}

public float position_of(uint target, uint size, float ratio) {
    return clamp((float(target) + 0.5) * ratio - 0.5, 0.0, float(size - 1u));
}

public place place_of(float position, uint last) {
    const uint corner = min(uint(position), last);
    return { corner, position - float(corner) };
}

public place place_within(float at, uint size) {
    const float position = asfloat(clamp(asint(at), 0, asint(float(size - 1u))));
    const uint corner = uint(position);
    return { corner, position - float(corner) };
}

public T mix<T : __BuiltinFloatingPointType>(T left, T right, float part) {
    const T weight = T(part);
    return left * (T(1.0) - weight) + right * weight;
}

public struct operand {
    public uint offset;
    public uint batch;
    public uint channel;
    public uint row;
    public uint column;
}

public uint first_tap(uint phase, uint padding, uint stride, uint dilation, uint apart, uint most) {
    for (uint tap = 0u; tap < min(apart, most); tap++) {
        if (tap * dilation % stride == (phase + padding) % stride) {
            return tap;
        }
    }
    return most;
}
