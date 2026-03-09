// field-line.wgsl
// Placeholder WGSL shader for future WebGPU field line rendering.
// Currently the app uses WebGLRenderer with LineBasicMaterial.
// This file is reserved for the WebGPU upgrade path.
//
// When migrating to WebGPURenderer:
//   - Use this vertex shader to transform GSM positions to clip space.
//   - Pass 'closed' flag as a per-instance attribute to select colour.
//   - Implement a perceptually-uniform colour mapping (viridis) in the
//     fragment shader based on field-line arc-length parameter s.

struct Uniforms {
    modelViewProjection : mat4x4<f32>,
    // 0 = open (red), 1 = closed (blue)
    isClosed            : f32,
    // Arc-length normalised to [0,1] for colour mapping
    arcLengthNorm       : f32,
};

@group(0) @binding(0) var<uniform> u : Uniforms;

struct VertexInput {
    @location(0) position : vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clipPosition : vec4<f32>,
    @location(0)       arcParam     : f32,
    @location(1)       isClosed     : f32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clipPosition = u.modelViewProjection * vec4<f32>(in.position, 1.0);
    out.arcParam     = u.arcLengthNorm;
    out.isClosed     = u.isClosed;
    return out;
}

// Viridis colour map — 5-stop approximation
// Reference: Matplotlib viridis (perceptually uniform)
fn viridis(t: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.267, 0.005, 0.329);
    let c1 = vec3<f32>(0.283, 0.301, 0.557);
    let c2 = vec3<f32>(0.128, 0.566, 0.551);
    let c3 = vec3<f32>(0.369, 0.789, 0.383);
    let c4 = vec3<f32>(0.993, 0.906, 0.144);

    let s = clamp(t, 0.0, 1.0) * 4.0;
    let i = floor(s);
    let f = s - i;

    var col: vec3<f32>;
    if (i < 1.0) {
        col = mix(c0, c1, f);
    } else if (i < 2.0) {
        col = mix(c1, c2, f);
    } else if (i < 3.0) {
        col = mix(c2, c3, f);
    } else {
        col = mix(c3, c4, f);
    }
    return col;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Topology colour: closed = blue, open = red
    let closedColor = vec3<f32>(0.267, 0.533, 1.0);
    let openColor   = vec3<f32>(1.0,   0.267, 0.267);
    let topoColor   = mix(openColor, closedColor, in.isClosed);

    // Blend topology colour with viridis arc-length colouring
    let arcColor = viridis(in.arcParam);
    let finalColor = mix(topoColor, arcColor, 0.3);

    return vec4<f32>(finalColor, 0.7);
}
