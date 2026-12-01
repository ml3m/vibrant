// Diagnostic test for voxel overlap using rounded-cone SDF.
// Runs on GPU and reads back results for verification.
// Usage: cargo bench --bench test_voxel_overlap

use pollster::FutureExt;
use vibrant::gpu::Gpu;
use wgpu::{BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferDescriptor, BufferUsages, ShaderStages};

const MAX_VISITED_VOXELS: u32 = 5000;
const NUM_TESTS: usize = 4;
// We use scale_index = test_index * 2 for LINE_RADIUS_SCALE compatibility
// (voxelize expects segment i to use scale[i] and scale[i+1])
const MAX_SCALE_INDEX: usize = (NUM_TESTS - 1) * 2 + 1; // max index used = 6 for 4 tests

// ============================================================================
// Independent CPU f64 reference implementation of sdRoundCone (Quilez formula)
// ============================================================================

/// Computes the signed distance to a rounded cone (frustum with spherical caps).
/// Returns: (signed_distance, is_degenerate)
///
/// This is a direct port of the authoritative Quilez sdRoundCone to f64 for
/// numerical stability and independent verification.
///
/// For zero-length segments (l2 == 0), the Quilez formula is undefined.
/// This function returns (NaN, true) for such cases.
fn sd_round_cone_cpu(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    r1: f64,
    r2: f64,
) -> (f64, bool) {
    let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let pa = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];

    let l2 = ba[0]*ba[0] + ba[1]*ba[1] + ba[2]*ba[2];

    // Degenerate segment (point): Quilez formula undefined (division by zero)
    if l2 == 0.0 {
        return (f64::NAN, true);
    }

    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;

    let y = pa[0]*ba[0] + pa[1]*ba[1] + pa[2]*ba[2];
    let z = y - l2;

    let pa_l2_minus_ba_y = [
        pa[0]*l2 - ba[0]*y,
        pa[1]*l2 - ba[1]*y,
        pa[2]*l2 - ba[2]*y,
    ];
    let x2 = pa_l2_minus_ba_y[0]*pa_l2_minus_ba_y[0]
         + pa_l2_minus_ba_y[1]*pa_l2_minus_ba_y[1]
         + pa_l2_minus_ba_y[2]*pa_l2_minus_ba_y[2];
    let y2 = y * y * l2;
    let z2 = z * z * l2;

    let k = rr.signum() * rr * rr * x2;

    // Region 1: near endpoint b (past the end of the frustum)
    // Quilez: sign(z) * a2 * z2 > k
    if z.signum() * a2 * z2 > k {
        return ((x2 + z2).sqrt() * il2 - r2, false);
    }

    // Region 2: near endpoint a (before start of frustum)
    // Quilez: sign(y) * a2 * y2 < k
    if y.signum() * a2 * y2 < k {
        return ((x2 + y2).sqrt() * il2 - r1, false);
    }

    // Region 3: on the conical frustum body
    // Quilez: (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    return ((x2 * a2 * il2).sqrt() * il2 + y * rr * il2 - r1, false);
}

/// CPU reference for visit decision using half-diagonal test
fn should_visit_cpu(sdf: f64, half_diag: f64) -> f32 {
    if sdf <= half_diag { 1.0 } else { 0.0 }
}

/// Exhaustive CPU voxel enumeration for a rounded cone segment.
/// Returns the set of voxel coordinates that should be visited.
fn exhaustive_cpu_voxels(
    v0: [f64; 3],
    v1: [f64; 3],
    r0: f64,
    r1: f64,
) -> std::collections::HashSet<[i32; 3]> {
    let mut visited = std::collections::HashSet::new();
    let half_diag = (3.0_f64).sqrt() * 0.5;

    // Compute bounding box of the rounded cone
    let max_r = r0.max(r1);
    let min_x = v0[0].min(v1[0]) - max_r - 1.0;
    let max_x = v0[0].max(v1[0]) + max_r + 1.0;
    let min_y = v0[1].min(v1[1]) - max_r - 1.0;
    let max_y = v0[1].max(v1[1]) + max_r + 1.0;
    let min_z = v0[2].min(v1[2]) - max_r - 1.0;
    let max_z = v0[2].max(v1[2]) + max_r + 1.0;

    let i_min = min_x.floor() as i32;
    let i_max = max_x.floor() as i32;
    let j_min = min_y.floor() as i32;
    let j_max = max_y.floor() as i32;
    let k_min = min_z.floor() as i32;
    let k_max = max_z.floor() as i32;

    for i in i_min..=i_max {
        for j in j_min..=j_max {
            for k in k_min..=k_max {
                let voxel_center = [
                    i as f64 + 0.5,
                    j as f64 + 0.5,
                    k as f64 + 0.5,
                ];
                let (sdf, is_degenerate) = sd_round_cone_cpu(voxel_center, v0, v1, r0, r1);
                if !is_degenerate && sdf <= half_diag {
                    visited.insert([i, j, k]);
                }
            }
        }
    }

    visited
}

/// Test geometry definition
struct TestCase {
    name: &'static str,
    v0: [f64; 3],
    v1: [f64; 3],
    r0: f64,
    r1: f64,
}

/// All test cases (4 active)
const TEST_CASES: [TestCase; 4] = [
    // 0: Horizontal X-axis segment (original test)
    TestCase {
        name: "horizontal X-axis, tapered",
        v0: [-2.0, 0.0, 0.0],
        v1: [2.0, 0.0, 0.0],
        r0: 0.5,
        r1: 1.5,
    },
    // 1: Vertical Y-axis segment
    TestCase {
        name: "vertical Y-axis, tapered",
        v0: [0.0, -2.0, 0.0],
        v1: [0.0, 2.0, 0.0],
        r0: 0.5,
        r1: 1.5,
    },
    // 2: Z-axis tapered segment
    TestCase {
        name: "Z-axis, tapered",
        v0: [0.0, 0.0, -2.0],
        v1: [0.0, 0.0, 2.0],
        r0: 0.5,
        r1: 1.5,
    },
    // 3: General 3D oblique tapered segment
    TestCase {
        name: "oblique 3D, tapered",
        v0: [-2.0, -1.0, 0.0],
        v1: [2.0, 1.0, 1.0],
        r0: 0.5,
        r1: 1.5,
    },
];

fn main() {
    // Initialize GPU
    let gpu = Gpu::new().block_on().unwrap_or_else(|e| panic!("GPU init failed: {e}"));

    // Create shader module (imports production voxelize)
    let shader = gpu.shader("renderer/wgsl/test_voxel_overlap.wgsl");

    // Create bind group layout for group 0 (storage buffers)
    let bind_group_layout_0 = gpu.device().create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("test_voxel_overlap_bind_group_layout_0"),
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
            // array<atomic<u32>> for per-test-case counters
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(std::num::NonZeroU64::new(NUM_TESTS as u64 * 4).unwrap()),
                },
                count: None,
            },
            // array<vec4<u32>, 2> for per-test-case voxel offsets (16 bytes per vec4 for alignment)
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(std::num::NonZeroU64::new(NUM_TESTS as u64 * 16).unwrap()),
                },
                count: None,
            },
        ],
    });

    // Create bind group layout for group 1 (TRACTOGRAPHY uniform + LINE_RADIUS_SCALE)
    let bind_group_layout_1 = gpu.device().create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("test_voxel_overlap_bind_group_layout_1"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // LINE_RADIUS_SCALE at binding 7 (required by voxelize.wgsl)
            BindGroupLayoutEntry {
                binding: 7,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    // Create buffers
    let visited_voxels_size = (MAX_VISITED_VOXELS as usize * std::mem::size_of::<[i32; 4]>()) as u64;
    let visited_voxels_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("visited_voxels"),
        size: visited_voxels_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Initialize visited_voxels with sentinel value (-1) so uninitialized entries don't match test indices
    let sentinel: [i32; 4] = [-1, -1, -1, -1];
    let sentinel_bytes: Vec<u8> = (0..MAX_VISITED_VOXELS as usize)
        .flat_map(|_| sentinel.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    gpu.queue().write_buffer(&visited_voxels_buffer, 0, &sentinel_bytes);

    let visited_counter_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("visited_counter"),
        size: (NUM_TESTS * 4) as u64,  // 4 atomics
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Clear counter buffer (4 u32 zeros)
    let mut zero_data = Vec::new();
    for _ in 0..NUM_TESTS {
        zero_data.extend_from_slice(&0u32.to_le_bytes());
    }
    gpu.queue().write_buffer(&visited_counter_buffer, 0, &zero_data);

    // Create TRACTOGRAPHY uniform buffer (group 1, binding 0)
    // Tractography struct: volume(u32), line_crop(u32), radius(f32), alpha(f32), ...
    // We need at least volume and radius for voxelize to work
    let tractography_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("tractography_uniform"),
        size: 4 + 4 + 4 + 4 + 4 * 12,  // u32 volume, u32 line_crop, f32 radius, f32 alpha, padding for rest
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Write volume=256 (arbitrary for test), line_crop=0, radius=1.0, alpha=1.0
    let mut tractography_data = Vec::new();
    tractography_data.extend_from_slice(&256u32.to_le_bytes());  // volume
    tractography_data.extend_from_slice(&0u32.to_le_bytes());    // line_crop
    tractography_data.extend_from_slice(&1.0f32.to_le_bytes());  // radius
    tractography_data.extend_from_slice(&1.0f32.to_le_bytes());  // alpha
    // Pad remaining fields (12 f32s)
    for _ in 0..12 {
        tractography_data.extend_from_slice(&0.0f32.to_le_bytes());
    }
    gpu.queue().write_buffer(&tractography_buffer, 0, &tractography_data);

    // Create LINE_RADIUS_SCALE buffer (group 1, binding 7)
    // voxelize.wgsl expects segment i to read scale[i] and scale[i+1]
    // For independent test cases, we interleave: scale[0]=r0_0, scale[1]=r1_0, scale[2]=r0_1, scale[3]=r1_1
    // But test case 0 uses segment index 0 (reads scale[0], scale[1])
    // Test case 1 uses segment index 2 (reads scale[2], scale[3]) to avoid crossover
    let line_radius_scale_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("line_radius_scale"),
        size: (MAX_SCALE_INDEX + 1) as u64 * 4,  // (max index + 1) f32s
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut scale_data = vec![0.0f32; MAX_SCALE_INDEX + 1];
    // Test case 0 uses segment index 0
    scale_data[0] = TEST_CASES[0].r0 as f32;
    scale_data[1] = TEST_CASES[0].r1 as f32;
    // Test case 1 uses segment index 2
    scale_data[2] = TEST_CASES[1].r0 as f32;
    scale_data[3] = TEST_CASES[1].r1 as f32;
    // Test case 2 uses segment index 4
    scale_data[4] = TEST_CASES[2].r0 as f32;
    scale_data[5] = TEST_CASES[2].r1 as f32;
    // Test case 3 uses segment index 6
    scale_data[6] = TEST_CASES[3].r0 as f32;
    scale_data[7] = TEST_CASES[3].r1 as f32;
    let scale_bytes: Vec<u8> = scale_data.iter().flat_map(|f| f.to_le_bytes()).collect();
    gpu.queue().write_buffer(&line_radius_scale_buffer, 0, &scale_bytes);

    // Create VOXEL_OFFSETS uniform buffer (group 0, binding 2)
    // Partitions VISITED_VOXELS array into NUM_TESTS regions
    // Uses vec4<u32> for proper 16-byte alignment in uniform address space
    let voxel_offsets_buffer = gpu.device().create_buffer(&BufferDescriptor {
        label: Some("voxel_offsets"),
        size: (NUM_TESTS * 16) as u64,  // 2 * 16 bytes per vec4
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Each test case gets MAX_VISITED_VOXELS / NUM_TESTS slots
    let slots_per_test = MAX_VISITED_VOXELS / NUM_TESTS as u32;
    let mut offset_data = Vec::new();
    for i in 0..NUM_TESTS {
        // Write vec4<u32> (only x component used)
        offset_data.extend_from_slice(&(i as u32 * slots_per_test).to_le_bytes());
        // Pad with 3 zeros for vec4 alignment
        offset_data.extend_from_slice(&0u32.to_le_bytes());
        offset_data.extend_from_slice(&0u32.to_le_bytes());
        offset_data.extend_from_slice(&0u32.to_le_bytes());
    }
    gpu.queue().write_buffer(&voxel_offsets_buffer, 0, &offset_data);

    // Create bind groups for both groups
    // Group 0: storage buffers at bindings 0, 1; uniform at binding 2
    let bind_group_0 = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("test_voxel_overlap_bind_group_0"),
        layout: &bind_group_layout_0,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: visited_voxels_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: visited_counter_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: voxel_offsets_buffer.as_entire_binding() },
        ],
    });

    // Group 1: TRACTOGRAPHY uniform at binding 0, LINE_RADIUS_SCALE at binding 7
    let bind_group_1 = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("test_voxel_overlap_bind_group_1"),
        layout: &bind_group_layout_1,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: tractography_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: line_radius_scale_buffer.as_entire_binding() },
        ],
    });

    // Create pipeline layout with both bind group layouts
    let pipeline_layout = gpu.pipeline_layout(&[&bind_group_layout_0, &bind_group_layout_1]);

    // Create compute pipeline
    let pipeline = gpu.compute("test_voxel_overlap", &pipeline_layout, &shader);

    // Dispatch compute shader (one workgroup per test case)
    let num_tests = TEST_CASES.len() as u32;
    let mut encoder = gpu.cmd();
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("test_voxel_overlap"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bind_group_0, &[]);
        cpass.set_bind_group(1, &bind_group_1, &[]);
        cpass.dispatch_workgroups(num_tests, 1, 1);
    }

    gpu.submit(encoder);
    gpu.wait();

    // Read back visited voxels
    let visited_voxels_data: Vec<[i32; 4]> = gpu.read_buffer(&visited_voxels_buffer).block_on().unwrap_or_default();
    let visited_counter: Vec<u32> = gpu.read_buffer(&visited_counter_buffer).block_on().unwrap_or_default();

    println!("Visited counter: {:?}", visited_counter);

    // ========================================================================
    // Process each test case
    // ========================================================================

    let mut total_results = Vec::new();

    for (idx, tc) in TEST_CASES.iter().enumerate() {
        println!("\n{}", "=".repeat(60));
        println!("TEST CASE {}: {}", idx, tc.name);
        println!("v0 = {:?}, r0 = {}", tc.v0, tc.r0);
        println!("v1 = {:?}, r1 = {}", tc.v1, tc.r1);

        // Extract visited voxels for this test case
        let total_visited = visited_counter[idx] as usize;
        let mut gpu_visited: std::collections::HashSet<[i32; 3]> = std::collections::HashSet::new();
        let mut duplicates = 0;

        // Find entries for this test case (entry[3] == index)
        for entry in &visited_voxels_data {
            if entry[3] == idx as i32 {
                let voxel = [entry[0], entry[1], entry[2]];
                if !gpu_visited.insert(voxel) {
                    duplicates += 1;
                }
            }
        }

        // Compute exhaustive CPU reference
        let cpu_visited = exhaustive_cpu_voxels(tc.v0, tc.v1, tc.r0, tc.r1);

        // Debug: show all voxels for test 1
        if idx == 1 {
            let mut sorted: Vec<_> = gpu_visited.iter().collect();
            sorted.sort();
            println!("GPU visited voxels (test 1, sorted): {:?}", sorted);

            // Also show CPU voxels
            let mut cpu_sorted: Vec<_> = cpu_visited.iter().collect();
            cpu_sorted.sort();
            println!("CPU visited voxels (test 1, sorted): {:?}", cpu_sorted);
        }

        println!("\nGPU visited voxels: {}", gpu_visited.len());
        println!("CPU exhaustive voxels: {}", cpu_visited.len());
        if duplicates > 0 {
            println!("Duplicates in GPU output: {}", duplicates);
        }

        // Compare
        let false_negatives: Vec<_> = cpu_visited.difference(&gpu_visited).collect();
        let false_positives: Vec<_> = gpu_visited.difference(&cpu_visited).collect();

        println!("False negatives: {}", false_negatives.len());
        println!("False positives: {}", false_positives.len());

        // Boundary ambiguous: voxels where SDF is very close to half-diagonal
        let half_diag = (3.0_f64).sqrt() * 0.5;
        let mut boundary_ambiguous = 0;
        for voxel in &cpu_visited {
            let voxel_center = [
                voxel[0] as f64 + 0.5,
                voxel[1] as f64 + 0.5,
                voxel[2] as f64 + 0.5,
            ];
            let (sdf, _) = sd_round_cone_cpu(voxel_center, tc.v0, tc.v1, tc.r0, tc.r1);
            if (sdf - half_diag).abs() < 1e-3 {
                boundary_ambiguous += 1;
            }
        }
        if boundary_ambiguous > 0 {
            println!("Boundary-ambiguous voxels (|SDF - half_diag| < 1e-3): {}", boundary_ambiguous);
        }

        total_results.push((
            tc.name,
            cpu_visited.len(),
            gpu_visited.len(),
            false_negatives.len(),
            false_positives.len(),
            duplicates,
            boundary_ambiguous,
        ));
    }

    // ========================================================================
    // Summary table
    // ========================================================================
    println!("\n{}", "=".repeat(60));
    println!("| Test | Expected | GPU Visited | FN | FP | Duplicates | Boundary |");
    println!("|------|----------|-------------|-----|-----|------------|----------|");
    for (name, expected, gpu, fn_count, fp_count, dups, boundary) in &total_results {
        println!("| {} | {} | {} | {} | {} | {} | {} |",
            name.chars().next().unwrap_or('0'), expected, gpu, fn_count, fp_count, dups, boundary);
    }
    println!("{}", "=".repeat(60));

    // Check for any failures
    let any_fn = total_results.iter().any(|r| r.3 > 0);
    let any_fp = total_results.iter().any(|r| r.4 > 0);

    if any_fn {
        println!("\n⚠️  FALSE NEGATIVES DETECTED - voxelize candidate bounds are NOT conservative!");
    } else {
        println!("\n✓ No false negatives across all tests - voxelize is conservative");
    }

    if any_fp {
        println!("Note: Some tests have false positives (conservative over-visit) - acceptable for correctness");
    }
}