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

// Truncated cone with spherical end caps (Groß & Gumhold 2021, Quilez)
// Ray-casts a rounded cone connecting sphere(pa, ra) to sphere(pb, rb).
fn rounded_cone_intersection(ro: vec3<f32>, rd: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, ra: f32, rb: f32) -> f32
{
    let rr = ra - rb;
    if (abs(rr) < 1E-5) {
        return capsule_intersection(ro, rd, pa, pb, ra);
    }

    let ba = pb - pa;
    let oa = ro - pa;
    let ob = ro - pb;

    let m0 = dot(ba, ba);
    let m1 = dot(ba, oa);
    let m2 = dot(ba, rd);
    let m3 = dot(rd, oa);
    let m5 = dot(oa, oa);
    let m9 = m0 - rr * rr;

    var t_min = 1E6;

    // Body (conical frustum)
    let k2 = m9 - m2 * m2;
    let k1 = m9 * m3 - m1 * m2 + m2 * rr * ra;
    let k0 = m9 * m5 - m1 * m1 + 2.0 * m1 * rr * ra - m0 * ra * ra;

    let h = k1 * k1 - k2 * k0;
    if (h >= 0.0 && abs(k2) > 1E-6) {
        let t = (-k1 - sqrt(h)) / k2;
        let y = m1 - ra * rr + t * m2;
        if (y > 0.0 && y < m9 && t > 0.0) {
            t_min = t;
        }
    }

    // Cap at pa (sphere of radius ra)
    let h1 = m3 * m3 - m5 + ra * ra;
    if (h1 >= 0.0) {
        let t1 = -m3 - sqrt(h1);
        let y1 = m1 - ra * rr + t1 * m2;
        if (t1 > 0.0 && y1 <= 0.0 && t1 < t_min) {
            t_min = t1;
        }
    }

    // Cap at pb (sphere of radius rb)
    let m6 = dot(rd, ob);
    let m7 = dot(ob, ob);
    let h2 = m6 * m6 - m7 + rb * rb;
    if (h2 >= 0.0) {
        let t2 = -m6 - sqrt(h2);
        let y2 = m1 - ra * rr + t2 * m2;
        if (t2 > 0.0 && y2 >= m9 && t2 < t_min) {
            t_min = t2;
        }
    }

    return t_min;
}

// Analytical surface normal for rounded cone (truncated cone with spherical end caps)
fn rounded_cone_normal(p: vec3<f32>, pa: vec3<f32>, pb: vec3<f32>, ra: f32, rb: f32) -> vec3<f32> {
    let rr = ra - rb;
    let ba = pb - pa;
    let m0 = dot(ba, ba);
    let l = sqrt(m0);
    if (l < 1E-6) {
        return normalize(p - pa);
    }
    let u = ba / l;

    let oa = p - pa;
    let y = dot(oa, ba) - ra * rr;
    let m9 = m0 - rr * rr;

    if (y <= 0.0) {
        return normalize(p - pa);
    }
    if (y >= m9) {
        return normalize(p - pb);
    }

    let z = dot(oa, u);
    let r_perp = oa - z * u;
    let rho = length(r_perp);
    let radial = select(vec3<f32>(0.0), r_perp / rho, rho > 1E-6);

    let sin_alpha = rr / l;
    let cos_alpha = sqrt(max(m9, 0.0)) / l;

    return normalize(cos_alpha * radial + sin_alpha * u);
}


// https://iquilezles.org/articles/intersectors/
// Rounded cone intersection (iRoundedCone) - ORIGINAL QUILEZ EQUATION
// Returns vec4<f32>(t, normal) for hit, vec4<f32>(-1.0) for miss.
// Direct translation from GLSL, preserving all original logic and conditions.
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
    var h = k1 * k1 - k0 * k2;

    // Original: early exit if discriminant negative
    if (h < 0.0) {
        return vec4<f32>(-1.0);
    }

    // Original: body intersection (no k2 guard, no negative t check, early return)
    let t = (-sqrt(h) - k1) / k2;
    let y = m1 - ra * rr + t * m2;

    if (y > 0.0 && y < d2) {
        // Original has this check commented out: if (t > 0.0)
        return vec4<f32>(t, normalize(d2 * (oa + t * rd) - ba * y));
    }

    // Original: cap intersections
    let h1 = m3 * m3 - m5 + ra * ra;
    let h2 = m6 * m6 - m7 + rb * rb;

    // Original: if both caps miss
    if (max(h1, h2) < 0.0) {
        return vec4<f32>(-1.0);
    }

    // Original: cap at pa (radius ra)
    if (h1 > 0.0) {
        let t = -m3 - sqrt(h1);
        // Original condition: t < 1e20 (the large initial value)
        if (t < 1e20) {
            return vec4<f32>(t, normalize(oa + t * rd));
        }
    }

    // Original: cap at pb (radius rb)
    if (h2 > 0.0) {
        let t = -m6 - sqrt(h2);
        if (t < 1e20) {
            return vec4<f32>(t, normalize(ob + t * rd));
        }
    }

    return vec4<f32>(-1.0);
}
