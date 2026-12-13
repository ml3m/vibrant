use intersect;

// Inline sdRoundCone from voxelize.wgsl (avoids TRACTOGRAPHY uniform dependency)
// Authoritative Quilez formula: (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
// where a2 = l2 - rr*rr, il2 = 1/l2. For rr=0 this simplifies to sqrt(x2)*il2 - r1.
fn sdRoundCone(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {
    let ba = b - a;
    let pa = p - a;

    let l2 = dot(ba, ba);
    let rr = r1 - r2;

    let y = dot(pa, ba);
    let z = y - l2;

    let x2 = dot(pa * l2 - ba * y, pa * l2 - ba * y);
    let y2 = y * y * l2;
    let z2 = z * z * l2;

    let k = sign(rr) * rr * rr * x2;

    let il2 = 1.0 / l2;
    let a2 = l2 - rr * rr;

    // Region 1: near endpoint b (past the end of the frustum)
    if (sign(z) * z2 > k) {
        return sqrt(x2 + z2) * il2 - r2;
    }

    // Region 2: near endpoint a (before start of frustum)
    if (sign(y) * y2 < k) {
        return sqrt(x2 + y2) * il2 - r1;
    }

    // Region 3: on the conical frustum body
    // Authoritative Quilez: (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    // With a2 = l2, il2 = 1/l2: sqrt(x2 * l2 / l2) = sqrt(x2)
    // So: (sqrt(x2) + y * rr) * il2 - r1
    // For rr=0: sqrt(x2) * il2 - r1 (correct capsule SDF)
    return (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1;
}

// Use flat arrays instead of structs to avoid std430 layout mismatches
// SdfTestResult layout (64 bytes = 16 f32s):
// [0:3]   = p (vec3, 4th unused)
// [4:7]   = a (vec3)
// [8:11]  = b (vec3)
// [12]    = r1
// [13]    = r2
// [14]    = distance (output)
// [15]    = case_id (debug)

@group(0) @binding(0) var<storage, read_write> SDF_RESULTS: array<f32>;

// IntersectTestResult layout (112 bytes = 28 f32s):
// [0:3]   = ro (vec3)
// [4:7]   = rd (vec3)
// [8:11]  = pa (vec3)
// [12:15] = pb (vec3)
// [16]    = ra
// [17]    = rb
// [18]    = hit_t (output)
// [19]    = _pad1
// [20:23] = normal (vec3)
// [24]    = _pad2
// [25]    = case_id (debug)
// [26:27] = _pad_end

@group(0) @binding(1) var<storage, read_write> INTERSECT_RESULTS: array<f32>;

// Separate debug buffer to see raw memory layout
@group(0) @binding(2) var<storage, read_write> DEBUG_BUFFER: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;

    // Debug: write the expected offsets
    if (i == 0u) {
        DEBUG_BUFFER[0] = 0.0;  // p offset
        DEBUG_BUFFER[1] = 4.0;  // a offset
        DEBUG_BUFFER[2] = 8.0;  // b offset
        DEBUG_BUFFER[3] = 12.0; // r1 offset
        DEBUG_BUFFER[4] = 13.0; // r2 offset
        DEBUG_BUFFER[5] = 14.0; // distance offset
        DEBUG_BUFFER[6] = 15.0; // case_id offset
    }

    // =============================================
    // SDF TEST CASES (indices 0-9)
    // =============================================
    // Case 0: Equal radii (capsule) - outside point
    if (i == 0u) {
        let p = vec3<f32>(0.0, 3.0, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 1.0;
        let r2 = 1.0;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 0.0;

        DEBUG_BUFFER[10] = d;
        DEBUG_BUFFER[11] = 0.0;
    }

    // Case 1: Equal radii - on surface (side)
    if (i == 1u) {
        let p = vec3<f32>(0.0, 1.0, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 1.0;
        let r2 = 1.0;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 1.0;

        DEBUG_BUFFER[12] = d;
        DEBUG_BUFFER[13] = 1.0;
    }

    // Case 2: Equal radii - inside
    if (i == 2u) {
        let p = vec3<f32>(0.0, 0.5, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 1.0;
        let r2 = 1.0;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 2.0;

        DEBUG_BUFFER[14] = d;
        DEBUG_BUFFER[15] = 2.0;
    }

    // Case 3: Equal radii - near cap at b
    if (i == 3u) {
        let p = vec3<f32>(2.0, 1.5, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 1.0;
        let r2 = 1.0;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 3.0;

        DEBUG_BUFFER[16] = d;
        DEBUG_BUFFER[17] = 3.0;
    }

    // Case 4: Equal radii - near cap at a
    if (i == 4u) {
        let p = vec3<f32>(-2.0, 1.5, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 1.0;
        let r2 = 1.0;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 4.0;

        DEBUG_BUFFER[18] = d;
        DEBUG_BUFFER[19] = 4.0;
    }

    // Case 5: Increasing radius - outside
    if (i == 5u) {
        let p = vec3<f32>(0.0, 3.0, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 0.5;
        let r2 = 1.5;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 5.0;

        DEBUG_BUFFER[20] = d;
        DEBUG_BUFFER[21] = 5.0;
    }

    // Case 6: Increasing radius - on surface (should be approximately on frustum)
    if (i == 6u) {
        let p = vec3<f32>(0.0, 1.0, 0.0); // Midpoint, radius ~1.0
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 0.5;
        let r2 = 1.5;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 6.0;

        DEBUG_BUFFER[22] = d;
        DEBUG_BUFFER[23] = 6.0;
    }

    // Case 7: Decreasing radius - outside
    if (i == 7u) {
        let p = vec3<f32>(0.0, 3.0, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 1.5;
        let r2 = 0.5;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 7.0;

        DEBUG_BUFFER[24] = d;
        DEBUG_BUFFER[25] = 7.0;
    }

    // Case 8: Endpoint reversal test (a,b,r1,r2) vs (b,a,r2,r1)
    if (i == 8u) {
        let p = vec3<f32>(0.0, 2.0, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 0.5;
        let r2 = 1.5;
        let d1 = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d1;
        SDF_RESULTS[base + 15u] = 8.0;

        DEBUG_BUFFER[26] = d1;
        DEBUG_BUFFER[27] = 8.0;
    }

    // Case 9: Point on conical surface (increasing)
    if (i == 9u) {
        let p = vec3<f32>(0.0, 1.0, 0.0);
        let a = vec3<f32>(-2.0, 0.0, 0.0);
        let b = vec3<f32>(2.0, 0.0, 0.0);
        let r1 = 0.5;
        let r2 = 1.5;
        let d = sdRoundCone(p, a, b, r1, r2);
        let base = i * 16u;
        SDF_RESULTS[base + 0u] = p.x;
        SDF_RESULTS[base + 1u] = p.y;
        SDF_RESULTS[base + 2u] = p.z;
        SDF_RESULTS[base + 3u] = 0.0;
        SDF_RESULTS[base + 4u] = a.x;
        SDF_RESULTS[base + 5u] = a.y;
        SDF_RESULTS[base + 6u] = a.z;
        SDF_RESULTS[base + 7u] = 0.0;
        SDF_RESULTS[base + 8u] = b.x;
        SDF_RESULTS[base + 9u] = b.y;
        SDF_RESULTS[base + 10u] = b.z;
        SDF_RESULTS[base + 11u] = 0.0;
        SDF_RESULTS[base + 12u] = r1;
        SDF_RESULTS[base + 13u] = r2;
        SDF_RESULTS[base + 14u] = d;
        SDF_RESULTS[base + 15u] = 9.0;

        DEBUG_BUFFER[28] = d;
        DEBUG_BUFFER[29] = 9.0;
    }

    // =============================================
    // INTERSECTION TEST CASES (indices 16-25)
    // =============================================
    // Case 0: Equal radii - ray hitting side
    if (i == 16u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.0;
        let rb = 1.0;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 0.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[30] = result_val.x;
        DEBUG_BUFFER[31] = result_val.y;
        DEBUG_BUFFER[32] = result_val.z;
        DEBUG_BUFFER[33] = result_val.w;
    }

    // Case 1: Equal radii - ray hitting cap at b
    if (i == 17u) {
        let ro = vec3<f32>(2.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.0;
        let rb = 1.0;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 1.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[34] = result_val.x;
        DEBUG_BUFFER[35] = result_val.y;
        DEBUG_BUFFER[36] = result_val.z;
        DEBUG_BUFFER[37] = result_val.w;
    }

    // Case 2: Equal radii - ray missing
    if (i == 18u) {
        let ro = vec3<f32>(0.0, 5.0, 5.0);
        let rd = vec3<f32>(0.0, 0.0, -1.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.0;
        let rb = 1.0;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 2.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[38] = result_val.x;
        DEBUG_BUFFER[39] = result_val.y;
        DEBUG_BUFFER[40] = result_val.z;
        DEBUG_BUFFER[41] = result_val.w;
    }

    // Case 3: Equal radii - ray hitting side at angle
    if (i == 19u) {
        let ro = vec3<f32>(3.0, 0.0, 0.0);
        let rd = normalize(vec3<f32>(-1.0, 0.0, 0.0));
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.0;
        let rb = 1.0;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 3.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[42] = result_val.x;
        DEBUG_BUFFER[43] = result_val.y;
        DEBUG_BUFFER[44] = result_val.z;
        DEBUG_BUFFER[45] = result_val.w;
    }

    // Case 4: Increasing radius - ray hitting frustum
    if (i == 20u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 4.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[46] = result_val.x;
        DEBUG_BUFFER[47] = result_val.y;
        DEBUG_BUFFER[48] = result_val.z;
        DEBUG_BUFFER[49] = result_val.w;
    }

    // Case 5: Decreasing radius - ray hitting frustum
    if (i == 21u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.5;
        let rb = 0.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 5.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[50] = result_val.x;
        DEBUG_BUFFER[51] = result_val.y;
        DEBUG_BUFFER[52] = result_val.z;
        DEBUG_BUFFER[53] = result_val.w;
    }

    // Case 6: Increasing radius - ray hitting cap at a (smaller radius)
    if (i == 22u) {
        let ro = vec3<f32>(-2.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 6.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[54] = result_val.x;
        DEBUG_BUFFER[55] = result_val.y;
        DEBUG_BUFFER[56] = result_val.z;
        DEBUG_BUFFER[57] = result_val.w;
    }

    // Case 7: Increasing radius - ray hitting cap at b (larger radius)
    if (i == 23u) {
        let ro = vec3<f32>(2.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 7.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[58] = result_val.x;
        DEBUG_BUFFER[59] = result_val.y;
        DEBUG_BUFFER[60] = result_val.z;
        DEBUG_BUFFER[61] = result_val.w;
    }

    // Case 8: Endpoint reversal - same geometry, should give same t
    if (i == 24u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 8.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[62] = result_val.x;
        DEBUG_BUFFER[63] = result_val.y;
        DEBUG_BUFFER[64] = result_val.z;
        DEBUG_BUFFER[65] = result_val.w;
    }

    // Case 9: Check normal is unit length
    if (i == 25u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.0;
        let rb = 1.0;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 9.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[66] = result_val.x;
        DEBUG_BUFFER[67] = result_val.y;
        DEBUG_BUFFER[68] = result_val.z;
        DEBUG_BUFFER[69] = result_val.w;
    }

    // Case 10: Parallel ray against equal-radius capsule (k2 = 0 case)
    // ro = (3.1, 0, 0), rd = (-1, 0, 0), pa = (-2, 0, 0), pb = (2, 0, 0), ra = rb = 1.0
    // Tests division by zero in Quilez equation when rr=0 and ray parallel to axis
    // Ray is on axis, going left from x=3.1. Hits right cap (pb, x=2) at t=0.1, left cap (pa, x=-2) at t=4.1.
    // Correct behavior: return nearest hit (t=0.1 at pb).
    if (i == 26u) {
        let ro = vec3<f32>(3.1, 0.0, 0.0);
        let rd = vec3<f32>(-1.0, 0.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.0;
        let rb = 1.0;

        // Inline iRoundedCone with FIXED cap logic: check both caps, take minimum positive t
        let ba = pb - pa;
        let oa = ro - pa;
        let ob = ro - pb;

        let rr = ra - rb;
        let m0 = dot(ba, ba);
        let m1 = dot(ba, oa);
        let m2 = dot(ba, rd);
        let m3 = dot(rd, oa);
        let m5 = dot(oa, oa);
        let m6 = dot(rd, ob);
        let m7 = dot(ob, ob);

        let d2 = m0 - rr * rr;
        let k0 = m0 * m5 - m1 * m1 - ra * ra * m0;
        let k1 = m0 * m3 - m1 * m2 - ra * rr * m0;
        let k2 = m0 - m2 * m2 - rr * rr;

        var h = k1 * k1 - k0 * k2;

        // Debug body intersection
        DEBUG_BUFFER[90] = h;
        DEBUG_BUFFER[91] = k2;
        DEBUG_BUFFER[92] = k1;
        DEBUG_BUFFER[93] = k0;

        var result_val: vec4<f32> = vec4<f32>(-1.0);
        var best_t: f32 = 1e30;
        var best_n: vec3<f32> = vec3<f32>(0.0);

        // Body intersection (skip if k2 == 0 to avoid div by zero)
        if (h >= 0.0 && k2 != 0.0) {
            let t = (-sqrt(h) - k1) / k2;
            let y = m1 - ra * rr + t * m2;
            DEBUG_BUFFER[94] = t;
            DEBUG_BUFFER[95] = y;
            DEBUG_BUFFER[96] = d2;
            if (y > 0.0 && y < d2 && t > 0.0 && t < best_t) {
                best_t = t;
                best_n = normalize(d2 * (oa + t * rd) - ba * y);
            }
        }

        // Cap at pa (radius ra)
        h = m3 * m3 - m5 + ra * ra;
        DEBUG_BUFFER[97] = h;
        if (h > 0.0) {
            let t = -m3 - sqrt(h);
            DEBUG_BUFFER[98] = t;
            if (t > 0.0 && t < best_t) {
                best_t = t;
                best_n = normalize(oa + t * rd);
            }
        }

        // Cap at pb (radius rb)
        h = m6 * m6 - m7 + rb * rb;
        DEBUG_BUFFER[99] = h;
        if (h > 0.0) {
            let t = -m6 - sqrt(h);
            if (t > 0.0 && t < best_t) {
                best_t = t;
                best_n = normalize(ob + t * rd);
            }
        }

        if (best_t < 1e30) {
            result_val = vec4<f32>(best_t, best_n);
        }

        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 10.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[70] = result_val.x;
        DEBUG_BUFFER[71] = result_val.y;
        DEBUG_BUFFER[72] = result_val.z;
        DEBUG_BUFFER[73] = result_val.w;
    }

    // Case 11: Tapered cone, first orientation
    // ro = (0, 5, 0), rd = (0, -1, 0), pa = (-2, 0, 0), pb = (2, 0, 0), ra = 1.5, rb = 0.5
    if (i == 27u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 1.5;
        let rb = 0.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 11.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[74] = result_val.x;
        DEBUG_BUFFER[75] = result_val.y;
        DEBUG_BUFFER[76] = result_val.z;
        DEBUG_BUFFER[77] = result_val.w;
    }

    // Case 12: Same tapered cone, reversed endpoint representation
    // ro = (0, 5, 0), rd = (0, -1, 0), pa = (2, 0, 0), pb = (-2, 0, 0), ra = 0.5, rb = 1.5
    // Geometry identical to case 11, hit distance and normal should agree
    if (i == 28u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(2.0, 0.0, 0.0);
        let pb = vec3<f32>(-2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 12.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[78] = result_val.x;
        DEBUG_BUFFER[79] = result_val.y;
        DEBUG_BUFFER[80] = result_val.z;
        DEBUG_BUFFER[81] = result_val.w;
    }

    // Case 13: Opposite taper direction
    // ro = (0, 5, 0), rd = (0, -1, 0), pa = (-2, 0, 0), pb = (2, 0, 0), ra = 0.5, rb = 1.5
    if (i == 29u) {
        let ro = vec3<f32>(0.0, 5.0, 0.0);
        let rd = vec3<f32>(0.0, -1.0, 0.0);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;
        let result_val = iRoundedCone(ro, rd, pa, pb, ra, rb);
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u] = ro.x;
        INTERSECT_RESULTS[idx + 1u] = ro.y;
        INTERSECT_RESULTS[idx + 2u] = ro.z;
        INTERSECT_RESULTS[idx + 3u] = 0.0;
        INTERSECT_RESULTS[idx + 4u] = rd.x;
        INTERSECT_RESULTS[idx + 5u] = rd.y;
        INTERSECT_RESULTS[idx + 6u] = rd.z;
        INTERSECT_RESULTS[idx + 7u] = 0.0;
        INTERSECT_RESULTS[idx + 8u] = pa.x;
        INTERSECT_RESULTS[idx + 9u] = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result_val.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result_val.y;
        INTERSECT_RESULTS[idx + 21u] = result_val.z;
        INTERSECT_RESULTS[idx + 22u] = result_val.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 13.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        DEBUG_BUFFER[82] = result_val.x;
        DEBUG_BUFFER[83] = result_val.y;
        DEBUG_BUFFER[84] = result_val.z;
        DEBUG_BUFFER[85] = result_val.w;
    }

    // =============================================
    // DIAGNOSTIC TEST CASES (indices 30-31)
    // Inside endpoint sphere, oblique ray pointing outward
    // Records full Quilez intermediate state
    // =============================================

    // Case 30: Inside cap A (ra=0.5), ray pointing away from body
    // pa=(-2,0,0), pb=(2,0,0), ra=0.5, rb=1.5
    // ro=(-2,0,0.3), rd=(-0.8,0,0.6)
    if (i == 30u) {
        let ro = vec3<f32>(-2.0, 0.0, 0.3);
        let rd = vec3<f32>(-0.8, 0.0, 0.6);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;

        // Call ORIGINAL production function
        let result = iRoundedCone(ro, rd, pa, pb, ra, rb);

        // Recompute ALL intermediates for diagnostics (no new function)
        let ba = pb - pa;
        let oa = ro - pa;
        let ob = ro - pb;

        let rr = ra - rb;
        let m0 = dot(ba, ba);
        let m1 = dot(ba, oa);
        let m2 = dot(ba, rd);
        let m3 = dot(rd, oa);
        let m5 = dot(oa, oa);
        let m6 = dot(rd, ob);
        let m7 = dot(ob, ob);

        let d2 = m0 - rr * rr;
        let k2 = d2 - m2 * m2;
        let k1 = d2 * m3 - m1 * m2 + m2 * rr * ra;
        let k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra;
        let h = k1 * k1 - k0 * k2;

        var t_body1: f32 = 0.0;
        var t_body2: f32 = 0.0;
        var y_body1: f32 = 0.0;
        if (h >= 0.0 && k2 != 0.0) {
            let sqrt_h = sqrt(h);
            t_body1 = (-sqrt_h - k1) / k2;
            t_body2 = ( sqrt_h - k1) / k2;
            y_body1 = m1 - ra * rr + t_body1 * m2;
        }

        let h1 = m3 * m3 - m5 + ra * ra;
        let h2 = m6 * m6 - m7 + rb * rb;

        var t_capA_near: f32 = 0.0;
        var t_capA_far: f32 = 0.0;
        if (h1 > 0.0) {
            let sqrt_h1 = sqrt(h1);
            t_capA_near = -m3 - sqrt_h1;
            t_capA_far  = -m3 + sqrt_h1;
        }

        var t_capB_near: f32 = 0.0;
        var t_capB_far: f32 = 0.0;
        if (h2 > 0.0) {
            let sqrt_h2 = sqrt(h2);
            t_capB_near = -m6 - sqrt_h2;
            t_capB_far  = -m6 + sqrt_h2;
        }

        let inside_A = select(0u, 1u, length(oa) < ra);
        let inside_B = select(0u, 1u, length(ob) < rb);

        // Original Quilez: body branch selected immediately when y ∈ (0,d2) even if t<0
        var branch: u32 = 0u;
        if (h >= 0.0 && y_body1 > 0.0 && y_body1 < d2) {
            branch = 1u; // body (matches original behavior)
        }

        // Store in INTERSECT_RESULTS (standard layout)
        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u]  = ro.x;
        INTERSECT_RESULTS[idx + 1u]  = ro.y;
        INTERSECT_RESULTS[idx + 2u]  = ro.z;
        INTERSECT_RESULTS[idx + 3u]  = 0.0;
        INTERSECT_RESULTS[idx + 4u]  = rd.x;
        INTERSECT_RESULTS[idx + 5u]  = rd.y;
        INTERSECT_RESULTS[idx + 6u]  = rd.z;
        INTERSECT_RESULTS[idx + 7u]  = 0.0;
        INTERSECT_RESULTS[idx + 8u]  = pa.x;
        INTERSECT_RESULTS[idx + 9u]  = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result.y;
        INTERSECT_RESULTS[idx + 21u] = result.z;
        INTERSECT_RESULTS[idx + 22u] = result.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 0.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        // Store diagnostics in DEBUG_BUFFER at offset 100
        let base = 100u;
        DEBUG_BUFFER[base + 0u]  = 30.0;
        DEBUG_BUFFER[base + 1u]  = k2;
        DEBUG_BUFFER[base + 2u]  = h;
        DEBUG_BUFFER[base + 3u]  = t_body1;
        DEBUG_BUFFER[base + 4u]  = t_body2;
        DEBUG_BUFFER[base + 5u]  = y_body1;
        DEBUG_BUFFER[base + 6u]  = h1;
        DEBUG_BUFFER[base + 7u]  = h2;
        DEBUG_BUFFER[base + 8u]  = t_capA_near;
        DEBUG_BUFFER[base + 9u]  = t_capA_far;
        DEBUG_BUFFER[base + 10u] = t_capB_near;
        DEBUG_BUFFER[base + 11u] = t_capB_far;
        DEBUG_BUFFER[base + 12u] = f32(inside_A);
        DEBUG_BUFFER[base + 13u] = f32(inside_B);
        DEBUG_BUFFER[base + 14u] = f32(branch);
        DEBUG_BUFFER[base + 15u] = result.x;
        DEBUG_BUFFER[base + 16u] = select(0.0, 1.0, result.x >= 0.0);
    }

    // Case 31: Inside cap B (rb=1.5), ray pointing away from body
    // pa=(-2,0,0), pb=(2,0,0), ra=0.5, rb=1.5
    // ro=(2,0,1.0), rd=(0.8,0,0.6)
    if (i == 31u) {
        let ro = vec3<f32>(2.0, 0.0, 1.0);
        let rd = vec3<f32>(0.8, 0.0, 0.6);
        let pa = vec3<f32>(-2.0, 0.0, 0.0);
        let pb = vec3<f32>(2.0, 0.0, 0.0);
        let ra = 0.5;
        let rb = 1.5;

        let result = iRoundedCone(ro, rd, pa, pb, ra, rb);

        let ba = pb - pa;
        let oa = ro - pa;
        let ob = ro - pb;

        let rr = ra - rb;
        let m0 = dot(ba, ba);
        let m1 = dot(ba, oa);
        let m2 = dot(ba, rd);
        let m3 = dot(rd, oa);
        let m5 = dot(oa, oa);
        let m6 = dot(rd, ob);
        let m7 = dot(ob, ob);

        let d2 = m0 - rr * rr;
        let k2 = d2 - m2 * m2;
        let k1 = d2 * m3 - m1 * m2 + m2 * rr * ra;
        let k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra;
        let h = k1 * k1 - k0 * k2;

        var t_body1: f32 = 0.0;
        var t_body2: f32 = 0.0;
        var y_body1: f32 = 0.0;
        if (h >= 0.0 && k2 != 0.0) {
            let sqrt_h = sqrt(h);
            t_body1 = (-sqrt_h - k1) / k2;
            t_body2 = ( sqrt_h - k1) / k2;
            y_body1 = m1 - ra * rr + t_body1 * m2;
        }

        let h1 = m3 * m3 - m5 + ra * ra;
        let h2 = m6 * m6 - m7 + rb * rb;

        var t_capA_near: f32 = 0.0;
        var t_capA_far: f32 = 0.0;
        if (h1 > 0.0) {
            let sqrt_h1 = sqrt(h1);
            t_capA_near = -m3 - sqrt_h1;
            t_capA_far  = -m3 + sqrt_h1;
        }

        var t_capB_near: f32 = 0.0;
        var t_capB_far: f32 = 0.0;
        if (h2 > 0.0) {
            let sqrt_h2 = sqrt(h2);
            t_capB_near = -m6 - sqrt_h2;
            t_capB_far  = -m6 + sqrt_h2;
        }

        let inside_A = select(0u, 1u, length(oa) < ra);
        let inside_B = select(0u, 1u, length(ob) < rb);

        var branch: u32 = 0u;
        if (h >= 0.0 && y_body1 > 0.0 && y_body1 < d2) {
            branch = 1u;
        }

        let idx = (i - 16u) * 28u;
        INTERSECT_RESULTS[idx + 0u]  = ro.x;
        INTERSECT_RESULTS[idx + 1u]  = ro.y;
        INTERSECT_RESULTS[idx + 2u]  = ro.z;
        INTERSECT_RESULTS[idx + 3u]  = 0.0;
        INTERSECT_RESULTS[idx + 4u]  = rd.x;
        INTERSECT_RESULTS[idx + 5u]  = rd.y;
        INTERSECT_RESULTS[idx + 6u]  = rd.z;
        INTERSECT_RESULTS[idx + 7u]  = 0.0;
        INTERSECT_RESULTS[idx + 8u]  = pa.x;
        INTERSECT_RESULTS[idx + 9u]  = pa.y;
        INTERSECT_RESULTS[idx + 10u] = pa.z;
        INTERSECT_RESULTS[idx + 11u] = 0.0;
        INTERSECT_RESULTS[idx + 12u] = pb.x;
        INTERSECT_RESULTS[idx + 13u] = pb.y;
        INTERSECT_RESULTS[idx + 14u] = pb.z;
        INTERSECT_RESULTS[idx + 15u] = 0.0;
        INTERSECT_RESULTS[idx + 16u] = ra;
        INTERSECT_RESULTS[idx + 17u] = rb;
        INTERSECT_RESULTS[idx + 18u] = result.x;
        INTERSECT_RESULTS[idx + 19u] = 0.0;
        INTERSECT_RESULTS[idx + 20u] = result.y;
        INTERSECT_RESULTS[idx + 21u] = result.z;
        INTERSECT_RESULTS[idx + 22u] = result.w;
        INTERSECT_RESULTS[idx + 23u] = 0.0;
        INTERSECT_RESULTS[idx + 24u] = 0.0;
        INTERSECT_RESULTS[idx + 25u] = 0.0;
        INTERSECT_RESULTS[idx + 26u] = 0.0;
        INTERSECT_RESULTS[idx + 27u] = 0.0;

        let base = 120u;
        DEBUG_BUFFER[base + 0u]  = 31.0;
        DEBUG_BUFFER[base + 1u]  = k2;
        DEBUG_BUFFER[base + 2u]  = h;
        DEBUG_BUFFER[base + 3u]  = t_body1;
        DEBUG_BUFFER[base + 4u]  = t_body2;
        DEBUG_BUFFER[base + 5u]  = y_body1;
        DEBUG_BUFFER[base + 6u]  = h1;
        DEBUG_BUFFER[base + 7u]  = h2;
        DEBUG_BUFFER[base + 8u]  = t_capA_near;
        DEBUG_BUFFER[base + 9u]  = t_capA_far;
        DEBUG_BUFFER[base + 10u] = t_capB_near;
        DEBUG_BUFFER[base + 11u] = t_capB_far;
        DEBUG_BUFFER[base + 12u] = f32(inside_A);
        DEBUG_BUFFER[base + 13u] = f32(inside_B);
        DEBUG_BUFFER[base + 14u] = f32(branch);
        DEBUG_BUFFER[base + 15u] = result.x;
        DEBUG_BUFFER[base + 16u] = select(0.0, 1.0, result.x >= 0.0);
    }
}