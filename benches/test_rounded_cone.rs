// Diagnostic test for rounded cone WGSL functions (sdRoundCone, iRoundedCone).
// Runs on GPU and reads back results for verification.
// Usage: cargo bench --bench test_rounded_cone

use pollster::FutureExt;
use vibrant::gpu::Gpu;
use wgpu::{BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferDescriptor, BufferUsages, ShaderStages};

// WGSL std430 layout using flat f32 arrays (avoids struct padding issues)
// SDF_RESULTS: array<f32> - each test case uses 16 f32s (64 bytes)
//   [0:3]   = p (vec3, 4th unused)
//   [4:7]   = a (vec3)
//   [8:11]  = b (vec3)
//   [12]    = r1
//   [13]    = r2
//   [14]    = distance (output)
//   [15]    = case_id (debug)
//
// INTERSECT_RESULTS: array<f32> - each test case uses 28 f32s (112 bytes)
//   [0:3]   = ro (vec3)
//   [4:7]   = rd (vec3)
//   [8:11]  = pa (vec3)
//   [12:15] = pb (vec3)
//   [16]    = ra
//   [17]    = rb
//   [18]    = hit_t (output)
//   [19]    = _pad1
//   [20:23] = normal (vec3)
//   [24]    = _pad2
//   [25]    = case_id (debug)
//   [26:27] = _pad_end

const NUM_SDF_TESTS: u32 = 10;
const NUM_INTERSECT_TESTS: u32 = 14;           // CPU verification count (standard tests only)
const NUM_INTERSECT_TESTS_ALLOC: u32 = 16;     // Buffer allocation count (includes diagnostic cases 30,31)
const SDF_STRIDE: usize = 16;                  // f32s per SDF test case
const INTERSECT_STRIDE: usize = 28;            // f32s per Intersect test case
const DEBUG_SIZE: u32 = 140;                   // f32 elements (expanded for diagnostic cases)

// Miss sentinel value (matches production iRoundedCone)
const MISS_SENTINEL: f32 = 1e6;

fn main() {
    // Initialize GPU
    let gpu = Gpu::new().block_on().unwrap_or_else(|e| panic!("GPU init failed: {e}"));

    // Create shader module
    let shader = gpu.shader("renderer/wgsl/test_rounded_cone.wgsl");

    // Create bind group layout
    let sdf_buffer_size = (NUM_SDF_TESTS as usize * SDF_STRIDE * std::mem::size_of::<f32>()) as u64;
    let intersect_buffer_size = (NUM_INTERSECT_TESTS_ALLOC as usize * INTERSECT_STRIDE * std::mem::size_of::<f32>()) as u64;
    let debug_buffer_size = (DEBUG_SIZE as usize * std::mem::size_of::<f32>()) as u64;

    let bind_group_layout = gpu.device().create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("test_rounded_cone_bind_group_layout"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    // Create buffers
    let sdf_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("sdf_results"),
        size: sdf_buffer_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let intersect_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("intersect_results"),
        size: intersect_buffer_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let debug_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("debug_buffer"),
        size: debug_buffer_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // Create bind group
    let bind_group = gpu.binding(
        "test_rounded_cone_bind_group",
        &bind_group_layout,
        vec![
            sdf_buffer.as_entire_binding(),
            intersect_buffer.as_entire_binding(),
            debug_buffer.as_entire_binding(),
        ],
    );

    // Create pipeline layout
    let pipeline_layout = gpu.pipeline_layout(&[&bind_group_layout]);

    // Create compute pipeline
    let pipeline = gpu.compute("test_rounded_cone", &pipeline_layout, &shader);

    // Dispatch compute shader (enough workgroups to cover all test cases up to index 31)
    let mut encoder = gpu.cmd();
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("test_rounded_cone"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        // Dispatch 32 workgroups of 1 thread each to cover indices 0-31 (includes diagnostic cases 30,31)
        cpass.dispatch_workgroups(32, 1, 1);
    }

    gpu.submit(encoder);
    gpu.wait();

    // Read back results
    let sdf_results: Vec<f32> = gpu.read_buffer(&sdf_buffer).block_on().unwrap_or_default();
    let intersect_results: Vec<f32> = gpu.read_buffer(&intersect_buffer).block_on().unwrap_or_default();
    let debug_results: Vec<f32> = gpu.read_buffer(&debug_buffer).block_on().unwrap_or_default();

    println!("Read {} SDF f32s, {} Intersect f32s, {} debug values", sdf_results.len(), intersect_results.len(), debug_results.len());

    // Print debug buffer
    println!("\n=== DEBUG BUFFER ===");
    for (i, &v) in debug_results.iter().enumerate() {
        if v != 0.0 || i < 70 {
            println!("  [{}] = {:.6}", i, v);
        }
    }

    // CPU-side expected values for SDF tests (verified against Quilez formula)
    // Cases 0-4: equal radii capsule (a=(-2,0,0), b=(2,0,0), r=1)
    // Cases 5,6,9: increasing radius (a=(-2,0,0), b=(2,0,0), r1=0.5, r2=1.5)
    // Case 7: decreasing radius (a=(-2,0,0), b=(2,0,0), r1=1.5, r2=0.5)
    // Case 8: increasing radius, point at (0,2,0)
    // Using original Quilez: a2 = l2 - rr*rr
    let sdf_expected = [
        2.0,          // 0: eq.out - point (0,3,0), dist to capsule axis=3, radius=1 → 3-1=2
        0.0,          // 1: eq.surf - point (0,1,0), dist to axis=1, radius=1 → 1-1=0
        -0.5,         // 2: eq.in - point (0,0.5,0), dist to axis=0.5, radius=1 → 0.5-1=-0.5
        0.5,          // 3: eq.capb - point (2,1.5,0), dist to cap center (2,0,0)=1.5, r=1 → 0.5
        0.5,          // 4: eq.capa - point (-2,1.5,0), dist to cap center (-2,0,0)=1.5, r=1 → 0.5
        2.105551,     // 5: inc.out - p=(0,3,0), Region 1: sqrt(3328)/16 - 1.5
        -0.031754,    // 6: inc.surf - p=(0,1,0), Region 3: (sqrt(240)-8)/16 - 0.5
        2.105551,     // 7: dec.out - p=(0,3,0), Region 2 (symmetric): sqrt(3328)/16 - 1.5
        0.936492,     // 8: rev.d1 - p=(0,2,0), Region 3: (sqrt(960)-8)/16 - 0.5
        -0.031754,    // 9: inc.s2 - same as case 6
    ];

    // CPU-side expected values for intersection tests (matching production iRoundedCone behavior)
    // Capsule axis is along x from -2 to 2. Rays are along y at various x positions.
    // Caps are hemispheres at endpoints (not flat disks).
    // CORRECTED with fixed Quilez k0/k1/k2 formulas (matching https://iquilezles.org/articles/intersectors/)
    let intersect_expected = [
        (4.0, [0.0, 1.0, 0.0]),           // 0: eq.side - ray at x=0, hits capsule side at y=1, normal=(0,1,0)
        (4.0, [0.0, 1.0, 0.0]),           // 1: eq.capb - ray at x=2, hits hemisphere cap at y=1, normal=(0,1,0)
        (MISS_SENTINEL, [0.0, 0.0, 0.0]), // 2: eq.miss - ray at z=5, misses (returns 1e6 sentinel)
        (0.0, [0.0, 0.0, 0.0]),           // 3: eq.ang - ray at y=0 from x=3, starts on hemisphere surface at x=2, t=0, normal undefined
        (3.967204, [-0.25, 0.968246, 0.0]), // 4: inc.fru - tapered [0.5,1.5], ray at x=0: body hits at t≈3.967, normal≈(-0.25,0.968,0)
        (3.967204, [0.25, 0.968246, 0.0]),  // 5: dec.fru - tapered [1.5,0.5], ray at x=0: body hits at t≈3.967, normal≈(0.25,0.968,0)
        (4.483603, [-0.25, 0.968246, 0.0]), // 6: inc.capa - ray at x=-2: body hit (not cap!) at t≈4.484, normal≈(-0.25,0.968,0)
        (3.5, [0.0, 1.0, 0.0]),           // 7: inc.capb - ray at x=2 (cap b, r=1.5), hits hemisphere at y=1.5, t=3.5, normal=(0,1,0)
        (3.967204, [-0.25, 0.968246, 0.0]), // 8: rev.t - same geometry as case 4, body hit at t≈3.967, normal≈(-0.25,0.968,0)
        (4.0, [0.0, 1.0, 0.0]),           // 9: norm - equal radii, side hit, normal unit length
        (0.1, [1.0, 0.0, 0.0]),           // 10: parallel - ray at x=3.1, hits right cap (r=1) at t=0.1, normal=(1,0,0)
        (3.967204, [0.25, 0.968246, 0.0]),  // 11: tapered [1.5,0.5] - same geometry as case 5, body hit
        (3.967204, [0.25, 0.968246, 0.0]),  // 12: rev.endpoints - reversed endpoints, identical geometry, body hit
        (3.967204, [-0.25, 0.968246, 0.0]), // 13: opp.taper - opposite taper [0.5,1.5], body hit, normal flipped
    ];

    // Verify SDF results
    println!("\n=== SDF TEST RESULTS (sdRoundCone) ===");
    println!("{:<4} | {:>12} | {:>12} | {:>8} | {:>8} | {:>10}", "Case", "Got", "Expected", "AbsErr", "RelErr", "Pass");
    println!("{}", "-".repeat(80));
    for i in 0..NUM_SDF_TESTS as usize {
        let base = i * SDF_STRIDE;
        if base + 14 >= sdf_results.len() { break; }

        let got = sdf_results[base + 14];
        let expected = sdf_expected[i];
        let abs_err = (got - expected).abs();
        let rel_err = if expected != 0.0 { abs_err / expected.abs() } else { abs_err };
        let pass = abs_err < 1e-4 || rel_err < 1e-3;

        let case_name = match i {
            0 => "eq.out",
            1 => "eq.surf",
            2 => "eq.in",
            3 => "eq.capb",
            4 => "eq.capa",
            5 => "inc.out",
            6 => "inc.surf",
            7 => "dec.out",
            8 => "rev.d1",
            9 => "inc.s2",
            _ => "?",
        };
        println!("{:<4} | {:>12.6} | {:>12.6} | {:>8.6} | {:>8.6} | {}",
            case_name, got, expected, abs_err, rel_err, if pass { "✓" } else { "✗" });
    }

    // Special check for reversal symmetry (case 8)
    if NUM_SDF_TESTS > 8 {
        let base = 8 * SDF_STRIDE;
        if base + 14 < sdf_results.len() {
            let d1 = sdf_results[base + 14];
            println!("\nReversal test (case 8): d1={:.6} (need d2 from swapped run for comparison)", d1);
        }
    }

    // Verify Intersection results
    println!("\n=== INTERSECTION TEST RESULTS (iRoundedCone) ===");
    println!("{:<4} | {:>10} | {:>10} | {:>12} | {:>10} | {:>10} | {:>10} | {:>8}",
        "Case", "Got_t", "Exp_t", "Normal", "Norm_len", "Outward?", "AbsErr", "Pass");
    println!("{}", "-".repeat(110));
    for i in 0..NUM_INTERSECT_TESTS as usize {
        let base = i * INTERSECT_STRIDE;
        if base + 23 >= intersect_results.len() { break; }

        let got_t = intersect_results[base + 18];
        let (expected_t, expected_normal) = intersect_expected[i];
        let normal = [
            intersect_results[base + 20],
            intersect_results[base + 21],
            intersect_results[base + 22],
        ];
        let normal_len = (normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2]).sqrt();

        // For MISS cases (t == MISS_SENTINEL) or t==0 (ray on surface), normal may be undefined; skip normal checks
        let is_miss_or_on_surface = (got_t == MISS_SENTINEL && expected_t == MISS_SENTINEL) || (got_t == 0.0 && expected_t == 0.0);

        // Check if normal points outward (only for hits with t > 0)
        let outward = if is_miss_or_on_surface { true } else { check_outward_normal(i, &normal, &expected_normal) };

        let abs_err = (got_t - expected_t).abs();
        let pass = if is_miss_or_on_surface {
            abs_err < 1e-3
        } else {
            abs_err < 1e-3
            && (normal_len - 1.0).abs() < 1e-3
            && outward
        };

        let case_name = match i {
            0 => "eq.side",
            1 => "eq.capb",
            2 => "eq.miss",
            3 => "eq.ang",
            4 => "inc.fru",
            5 => "dec.fru",
            6 => "inc.capa",
            7 => "inc.capb",
            8 => "rev.t",
            9 => "norm",
            10 => "parallel",
            11 => "tapered",
            12 => "rev.endpoints",
            13 => "opp.taper",
            _ => "?",
        };

        println!("{:<4} | {:>10.6} | {:>10.6} | ({:>6.3},{:>6.3},{:>6.3}) | {:>10.6} | {:>10} | {:>10.6} | {}",
            case_name, got_t, expected_t, normal[0], normal[1], normal[2], normal_len,
            if outward { "yes" } else { "no" }, abs_err, if pass { "✓" } else { "✗" });
    }

    // Normal length check (case 9)
    if NUM_INTERSECT_TESTS > 9 {
        let base = 9 * INTERSECT_STRIDE;
        if base + 22 < intersect_results.len() {
            let nlen = (intersect_results[base + 20].powi(2) +
                        intersect_results[base + 21].powi(2) +
                        intersect_results[base + 22].powi(2)).sqrt();
            println!("\nNormal unit length (case 9): len={:.6} {}",
                nlen, if (nlen - 1.0).abs() < 1e-5 { "✓" } else { "✗" });
        }
    }
}

fn check_outward_normal(_case: usize, normal: &[f32; 3], expected_normal: &[f32; 3]) -> bool {
    // Check if normal matches expected direction (dot product > 0.9)
    let dot = normal[0]*expected_normal[0] + normal[1]*expected_normal[1] + normal[2]*expected_normal[2];
    dot > 0.9
}