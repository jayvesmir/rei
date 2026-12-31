struct light {
    float3 direction;
    float intensity;
    float3 color;
};

struct scene_data {
    light lights[2];
    float weights[3];
    float3 tint;
    uint count;
    float4x4 turns[2];
};

struct particle {
    float3 place;
    float mass;
    float3 speed;
};

ConstantBuffer<scene_data> scene;
RWStructuredBuffer<float> results;
StructuredBuffer<particle> particles;

[shader("compute")]
[numthreads(1, 1, 1)]
void gather() {
    results[0] = scene.lights[0].direction.x;
    results[1] = scene.lights[1].intensity;
    results[2] = scene.lights[1].color.z;
    results[3] = scene.weights[2];
    results[4] = scene.tint.y;
    results[5] = float(scene.count);
    results[6] = scene.turns[1][2][3];
    results[7] = particles[1].mass;
    results[8] = particles[2].speed.z;
}
