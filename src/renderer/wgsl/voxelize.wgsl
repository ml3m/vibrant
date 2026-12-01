use vertex;

@group(1) @binding(7) var<storage, read> LINE_RADIUS_SCALE: array<f32>;

// Returns the effective radius for the segment starting at `index`.
// Uses the max of both endpoint scale factors for conservative candidate bounds.
fn segment_radius(index: u32) -> f32 {
    let scale0 = LINE_RADIUS_SCALE[index];
    let scale1 = LINE_RADIUS_SCALE[index + 1];
    return TRACTOGRAPHY.radius * max(scale0, scale1);
}

// Returns the independent endpoint radii for the segment starting at `index`.
fn segment_radii(index: u32) -> vec2<f32> {
    let scale0 = LINE_RADIUS_SCALE[index];
    let scale1 = LINE_RADIUS_SCALE[index + 1];
    return vec2<f32>(TRACTOGRAPHY.radius * scale0, TRACTOGRAPHY.radius * scale1);
}

// Visits every voxel touched by the rounded cone around v0-v1. Works in
// a frame where x is the segment's major axis, sweeping one x-slab at a time.
// Candidate bounds use max(ra, rb) for conservativeness; final overlap test
// uses sdRoundCone with actual endpoint radii.
fn voxelize(index: u32, v0: Vertex, v1: Vertex) {
    let axes = rank(abs(v1.xyz - v0.xyz));
    let a = permute(v0.xyz, axes);
    let b = permute(v1.xyz, axes);
    let d = b - a;

    // Conservative candidate bounds using max endpoint radius
    let radii = segment_radii(index);
    let max_r = max(radii.x, radii.y);

    let i_min = i32(floor(min(a.x, b.x) - max_r));
    let i_max = i32(floor(max(a.x, b.x) + max_r));

    for (var i = i_min; i <= i_max; i++) {
        // The part of the segment within `max_r` of this slab.
        var t = vec2<f32>(0.0, 1.0);
        if (d.x != 0.0) {
            let t0 = (f32(i) - max_r - a.x) / d.x;
            let t1 = (f32(i) + 1.0 + max_r - a.x) / d.x;
            t = saturate(vec2<f32>(min(t0, t1), max(t0, t1)));
        }

        let p = a + d * t.x;
        let q = a + d * t.y;

        let lo = vec2<i32>(floor(min(p.yz, q.yz) - max_r));
        let hi = vec2<i32>(floor(max(p.yz, q.yz) + max_r));

        // Build capsule with max endpoint radius for overlap test (matches previous impl)
        let c = capsule(a, d, max_r);

        for (var j = lo.x; j <= hi.x; j++) {
            for (var k = lo.y; k <= hi.y; k++) {
                let voxel = vec3<i32>(i, j, k);

                // Convert from permuted to original coordinates
                let voxel_original = unpermute(voxel, axes);

                // Calculate voxel centre in original coordinates
                let voxel_center = vec3<f32>(voxel_original) + 0.5;

                // Rounded-cone SDF overlap test
                let sdf = sdRoundCone(
                    voxel_center,
                    v0.xyz,
                    v1.xyz,
                    radii.x,
                    radii.y
                );

                if (sdf <= sqrt(3.0) * 0.5) {
                    visit_voxel(voxel_original, index, v0, v1);
                }
            }
        }
    }
}

// Conservative capsule-voxel overlap test: rejects a voxel only on a
// separating axis, from the tube's silhouette edges (d × eᵢ) or the
// closest-point direction.
struct Capsule {
    a: vec3<f32>,
    d: vec3<f32>,
    radius: f32,
    edge_limit: vec3<f32>,
}

fn capsule(a: vec3<f32>, d: vec3<f32>, radius: f32) -> Capsule {
    let edge_limit = vec3<f32>(
        extent(vec3<f32>(0.0, d.z, -d.y), radius),
        extent(vec3<f32>(-d.z, 0.0, d.x), radius),
        extent(vec3<f32>(d.y, -d.x, 0.0), radius),
    );
    return Capsule(a, d, radius, edge_limit);
}

fn touches(c: Capsule, voxel: vec3<f32>) -> bool {
    let offset = voxel + 0.5 - (c.a + 0.5 * c.d);

    // offset · (d × eᵢ) for all three edges at once.
    if (any(abs(cross(offset, c.d)) > c.edge_limit)) { return false; }

    let p = c.a + c.d * saturate(dot(voxel + 0.5 - c.a, c.d) / max(dot(c.d, c.d), 1e-12));
    let n = p - clamp(p, voxel, voxel + 1.0);

    return abs(dot(offset, n)) <= 0.5 * abs(dot(c.d, n)) + extent(n, c.radius);
}

// Half-extent along `n` of a voxel plus a ball of `radius`.
fn extent(n: vec3<f32>, radius: f32) -> f32 {
    return radius * length(n) + 0.5 * dot(abs(n), vec3<f32>(1.0));
}

// Axis indices sorted by descending value.
fn rank(v: vec3<f32>) -> vec3<u32> {
    if (v.x >= v.y && v.x >= v.z) { return select(vec3<u32>(0u, 2u, 1u), vec3<u32>(0u, 1u, 2u), v.y >= v.z); }
    if (v.y >= v.z) { return select(vec3<u32>(1u, 2u, 0u), vec3<u32>(1u, 0u, 2u), v.x >= v.z); }
    return select(vec3<u32>(2u, 1u, 0u), vec3<u32>(2u, 0u, 1u), v.x >= v.y);
}

fn permute(v: vec3<f32>, axes: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(v[axes.x], v[axes.y], v[axes.z]);
}

fn unpermute(v: vec3<i32>, axes: vec3<u32>) -> vec3<i32> {
    var result: vec3<i32>;
    result[axes.x] = v.x;
    result[axes.y] = v.y;
    result[axes.z] = v.z;
    return result;
}

// https://iquilezles.org/articles/distfunctions/
// Round cone SDF (sdRoundCone) for arbitrary endpoints.
// Returns signed distance to the surface of a rounded cone.
// Positive = outside, zero = on surface, negative = inside.
fn sdRoundCone(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {
    let ba = b - a;
    let l2 = dot(ba, ba);
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;

    let pa = p - a;
    let y = dot(pa, ba);
    let z = y - l2;

    let x2 = dot(pa * l2 - ba * y, pa * l2 - ba * y);
    let y2 = y * y * l2;
    let z2 = z * z * l2;

    let k = sign(rr) * rr * rr * x2;

    if (sign(z) * a2 * z2 > k) {
        return sqrt(x2 + z2) * il2 - r2;
    }

    if (sign(y) * a2 * y2 < k) {
        return sqrt(x2 + y2) * il2 - r1;
    }

    return (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1;
}
