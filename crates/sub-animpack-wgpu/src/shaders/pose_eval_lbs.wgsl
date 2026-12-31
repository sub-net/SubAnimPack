// Portable baseline WGSL: precomputed palettes, 4-influence linear-blend skinning.
// Validated under naga::valid::Capabilities::empty() (f32 only, <= 5 storage buffers).

struct SkinParams {
    counts: vec4<u32>, // x=vertex_count, y=joint_count, z=instance_count, w=reserved
}

struct VertexIn {
    pos: vec4<f32>,
    normal: vec4<f32>,
    joints: vec4<u32>,
    weights: vec4<f32>,
}

struct VertexOut {
    pos: vec4<f32>,
    normal: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SkinParams;
@group(0) @binding(1) var<storage, read> palette_mats: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> verts_in: array<VertexIn>;
@group(0) @binding(3) var<storage, read_write> verts_out: array<VertexOut>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v_count = params.counts.x;
    let j_count = params.counts.y;
    let inst_count = params.counts.z;
    let total = v_count * inst_count;
    if (gid.x >= total) {
        return;
    }
    let inst = gid.x / v_count;
    let v_idx = gid.x - inst * v_count;
    let base_j = inst * j_count;
    let v = verts_in[v_idx];

    if (any(v.joints >= vec4<u32>(j_count))) {
        verts_out[gid.x] = VertexOut(vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

    var acc_p = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc_n = vec3<f32>(0.0, 0.0, 0.0);

    let m0 = palette_mats[base_j + v.joints.x];
    let m1 = palette_mats[base_j + v.joints.y];
    let m2 = palette_mats[base_j + v.joints.z];
    let m3 = palette_mats[base_j + v.joints.w];

    let p = vec4<f32>(v.pos.xyz, 1.0);
    acc_p += (m0 * p) * v.weights.x;
    acc_p += (m1 * p) * v.weights.y;
    acc_p += (m2 * p) * v.weights.z;
    acc_p += (m3 * p) * v.weights.w;

    let n = v.normal.xyz;
    acc_n += (m0 * vec4<f32>(n, 0.0)).xyz * v.weights.x;
    acc_n += (m1 * vec4<f32>(n, 0.0)).xyz * v.weights.y;
    acc_n += (m2 * vec4<f32>(n, 0.0)).xyz * v.weights.z;
    acc_n += (m3 * vec4<f32>(n, 0.0)).xyz * v.weights.w;

    let n_len = length(acc_n);
    var out_n = vec3<f32>(0.0, 1.0, 0.0);
    if (n_len > 1e-6) {
        out_n = acc_n / n_len;
    }

    verts_out[gid.x].pos = vec4<f32>(acc_p.xyz, 1.0);
    verts_out[gid.x].normal = vec4<f32>(out_n, 0.0);
}
