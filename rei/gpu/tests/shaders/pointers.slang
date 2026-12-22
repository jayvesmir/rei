struct pair {
    float first;
    float second;
}

struct link {
    link* next;
    float value;
}

[shader("compute")]
[numthreads(4, 1, 1)]
void fill_numbers(uint3 thread : SV_DispatchThreadID, uniform float* target, uniform float factor) {
    target[thread.x] = float(thread.x) * factor;
}

[shader("compute")]
[numthreads(4, 1, 1)]
void fill_pairs(uint3 thread : SV_DispatchThreadID, uniform pair* target, uniform float factor) {
    target[thread.x].second = float(thread.x) * factor;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void walk_links(uniform link* first, uniform uint count) {
    link* at = first;
    for (uint i = 0u; i < count; i++) {
        at->value = float(i + 1u);
        at = at->next;
    }
}
