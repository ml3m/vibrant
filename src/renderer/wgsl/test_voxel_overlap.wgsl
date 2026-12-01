use uniforms;
use vertex;
use voxelize;

@group(0) @binding(0) var<storage, read_write> VISITED_VOXELS: array<vec4<i32>>;
@group(0) @binding(1) var<storage, read_write> VISITED_COUNTERS: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> VOXEL_OFFSETS: array<vec4<u32>, 4>;

@group(1) @binding(0) var<uniform> TRACTOGRAPHY: Tractography;

// LINE_RADIUS_SCALE is already declared in voxelize.wgsl via `use voxelize;`

// Diagnostic visit_voxel that records visited voxels for validation
// voxel: the visited voxel coordinates (in original coordinate frame)
// index: segment index passed by voxelize (0, 2, 4, or 6)
fn visit_voxel(voxel: vec3<i32>, index: u32, v0: Vertex, v1: Vertex) {
    // Map segment index to test case index for buffer partitioning
    // Test case 0 uses segment index 0, test case 1 uses 2, test case 2 uses 4, test case 3 uses 6
    let test_index = index / 2u;
    let idx = atomicAdd(&VISITED_COUNTERS[test_index], 1u);
    let base = VOXEL_OFFSETS[test_index].x;
    let total_idx = base + idx;
    if (total_idx < arrayLength(&VISITED_VOXELS)) {
        VISITED_VOXELS[total_idx] = vec4<i32>(voxel.x, voxel.y, voxel.z, i32(test_index));
    }
}

fn debug_print_voxel(index: u32, voxel: vec3<i32>, sdf: f32) {
    // Debug function - no-op in release
}

struct TestParams {
    v0: vec3<f32>,
    v1: vec3<f32>,
    r0: f32,
    r1: f32,
}

fn get_test_params(index: u32) -> TestParams {
    // Returns parameters for each test case
    // Workgroup_id in X = test case index
    // 0: Horizontal X-axis segment (uses segment index 0 in voxelize)
    // 1: Vertical Y-axis segment (uses segment index 2 in voxelize)
    // 2: Z-axis segment (uses segment index 4 in voxelize)
    // 3: General 3D oblique segment (uses segment index 6 in voxelize)
    if (index == 0u) {
        // Horizontal along X: -2 to 2, r=0.5 → 1.5
        return TestParams(vec3<f32>(-2.0, 0.0, 0.0), vec3<f32>(2.0, 0.0, 0.0), 0.5, 1.5);
    }
    if (index == 1u) {
        // Vertical along Y: -2 to 2, r=0.5 → 1.5
        // Uses segment index 2 to avoid LINE_RADIUS_SCALE crossover with test 0
        return TestParams(vec3<f32>(0.0, -2.0, 0.0), vec3<f32>(0.0, 2.0, 0.0), 0.5, 1.5);
    }
    if (index == 2u) {
        // Z-axis: -2 to 2, r=0.5 → 1.5
        // Uses segment index 4
        return TestParams(vec3<f32>(0.0, 0.0, -2.0), vec3<f32>(0.0, 0.0, 2.0), 0.5, 1.5);
    }
    // index == 3u: General 3D oblique: (-2,-1,0) to (2,1,1), r=0.5 → 1.5
    // Uses segment index 6
    return TestParams(vec3<f32>(-2.0, -1.0, 0.0), vec3<f32>(2.0, 1.0, 1.0), 0.5, 1.5);
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;

    let params = get_test_params(index);

    // Create Vertex objects (clip field unused in voxelize)
    let vertex_v0 = Vertex(params.v0, vec3<f32>(0.0, 0.0, 0.0));
    let vertex_v1 = Vertex(params.v1, vec3<f32>(0.0, 0.0, 0.0));

    // Map test case index to segment index for LINE_RADIUS_SCALE compatibility
    // voxelize expects segment i to read scale[i] and scale[i+1]
    // Test 0 uses segment index 0, Test 1 uses segment index 2, Test 2 uses 4, Test 3 uses 6
    let segment_index = index * 2u;

    // Call PRODUCTION voxelize with segment index
    // Uses diagnostic visit_voxel defined above (shadowing the production ones)
    voxelize(segment_index, vertex_v0, vertex_v1);
}