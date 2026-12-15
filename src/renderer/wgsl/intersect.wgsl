// https://iquilezles.org/articles/intersectors
// https://www.shadertoy.com/view/Xt3SzX
fn capsule_intersection(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, r: f32) -> f32
{
    let ba = pb - pa;
    let oa = ro - pa;

    let baba = dot(ba,ba);
    let bard = dot(ba,rd);
    let baoa = dot(ba,oa);
    let rdoa = dot(rd,oa);
    let oaoa = dot(oa,oa);

    var a = baba      - bard*bard;
    var b = baba*rdoa - baoa*bard;
    var c = baba*oaoa - baoa*baoa - r*r*baba;
    var h = b*b - a*c;

    if (h>=0.0) {
        let t = (-b - sqrt(h)) / a;
        let y = baoa + t*bard;

        // body
        if(y > 0.0 && y < baba) { return t; }

        // caps
        let oc = select(ro - pb, oa, y <= 0.0);

        b = dot(rd, oc);
        c = dot(oc, oc) - r*r;
        h = b*b - c;
        if (h > 0.0) { return -b - sqrt(h); }
    }

    return 1E6;
}

// https://iquilezles.org/articles/intersectors/
// Rounded cone intersection (iRoundedCone)
// Returns vec4<f32>(t, normal) for hit, vec4<f32>(1e6, 0, 0, 0) for miss.
// Miss sentinel changed to 1e6 (matching old capsule_intersection) so that
// valid negative intersections are distinguishable from misses.
fn iRoundedCone(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, ra: f32, rb: f32) -> vec4<f32> {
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

    if (h >= 0.0 && abs(k2) > 1e-6 * m0) {
        let t = (-sqrt(h) - k1) / k2;
        let y = m1 - ra * rr + t * m2;
        if (y > 0.0 && y < d2) {
            return vec4<f32>(t, normalize(d2 * (oa + t * rd) - ba * y));
        }
    }

    // Both endpoint spheres can overlap in projection. Keep the nearer entry.
    var hit = vec4<f32>(1e6, 0.0, 0.0, 0.0);
    let h1 = m3 * m3 - m5 + ra * ra;
    let h2 = m6 * m6 - m7 + rb * rb;
    if (h1 >= 0.0) {
        let t = -m3 - sqrt(h1);
        hit = vec4<f32>(t, normalize(oa + t * rd));
    }
    if (h2 >= 0.0) {
        let t = -m6 - sqrt(h2);
        if (t < hit.x) {
            hit = vec4<f32>(t, normalize(ob + t * rd));
        }
    }
    return hit;
}
