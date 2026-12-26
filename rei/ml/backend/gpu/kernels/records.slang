module records;

public struct record {
    public uint high;
    public uint low;
    public uint place;

    public bool goes_before(record other) {
        return high < other.high || (high == other.high && low < other.low);
    }
}

public record load(StructuredBuffer<uint> records, uint index, bool is_wide) {
    const uint at = index * (is_wide ? 3u : 2u);
    record found;
    found.high = records[at];
    found.low = is_wide ? records[at + 1u] : 0u;
    found.place = records[at + (is_wide ? 2u : 1u)];
    return found;
}

public void store(RWStructuredBuffer<uint> records, uint index, record given, bool is_wide) {
    const uint at = index * (is_wide ? 3u : 2u);
    records[at] = given.high;
    if (is_wide) {
        records[at + 1u] = given.low;
    }
    records[at + (is_wide ? 2u : 1u)] = given.place;
}
