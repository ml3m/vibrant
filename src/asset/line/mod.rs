pub mod occupancy;
pub mod voxel_index;

use std::{any::type_name, iter::zip};

use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use glam::{Mat4, Vec4};
use itertools::Itertools;
use random_color::{options::Luminosity, RandomColor};
use strum::EnumIter;
use wgpu::{
    util::{BufferInitDescriptor, DeviceExt},
    *,
};

use crate::{
    asset::{
        colormap::{Colormap, ColormapSelection},
        line::{occupancy::OccupancyBuffer, voxel_index::VoxelIndexBuffer},
        texture::{MipTexture3D, R32Float, R32Uint},
    },
    controller::settings::Settings,
    file::{bounds::Bounds, LineFile, TrackScalarFile},
    gpu::Gpu,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumIter)]
pub enum LineColorMode {
    Tangent,
    Color,
    Scalar,
}

#[derive(Debug)]
pub struct GlobalLineSettings {
    pub selected: Option<bool>,
    pub visible: bool,
    pub color_mode: LineColorMode,
    pub color: [u8; 3],
}

#[derive(Debug, Clone)]
pub struct LineSettings {
    pub name: String,
    pub offset: u64,
    pub selected: bool,
    pub visible: bool,
    pub color: [u8; 3],
    pub color_mode: LineColorMode,
    pub colormap: ColormapSelection,
    pub crop_start: f32,
    pub crop_end: f32,
    pub crop: bool,
}

#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy)]
pub struct LineSettingsBuffer {
    visible: u32,
    color: [u8; 4],
    colormap: u32,
    crop_start: f32,
    crop_end: f32,
    crop: u32,
}

impl LineSettings {
    fn to_buffer(&self) -> LineSettingsBuffer {
        let [r, g, b] = self.color;

        let a = match self.color_mode {
            LineColorMode::Tangent => 0,
            LineColorMode::Color => 128,
            LineColorMode::Scalar => 255,
        };

        LineSettingsBuffer {
            visible: self.visible as u32,
            color: [r, g, b, a],
            colormap: self.colormap as u32,
            crop_start: self.crop_start,
            crop_end: self.crop_end,
            crop: self.crop as u32,
        }
    }
}

pub struct LineBuffer {
    global_settings: GlobalLineSettings,
    settings: Vec<LineSettings>,
    settings_buffer: Buffer,

    bounds: Bounds,

    vertices: Buffer,
    indices: Buffer,
    scalar: Buffer,
    radius_scale: Buffer,
    length: Buffer,
    offset: Buffer,

    materials: Buffer,

    raw_vertices: Buffer,
    line_ids: Buffer,
    line_starts_buffer: Buffer,

    transform: Buffer,

    // ACTIVE DATA (may be filtered for single-streamline selection):
    // Line starts for streamline selection - global vertex index where each streamline begins
    // Computed across all LineFiles, so a global streamline index can be mapped directly
    line_starts: Vec<u32>,

    // LineFile boundaries in the flattened vertex array (cumulative vertex counts per file)
    // Enables mapping global streamline index to the correct LineFile
    line_file_boundaries: Vec<u32>,

    // Cumulative streamline counts per file (for global-to-local streamline index mapping)
    // Each entry is the running total of streamlines up to and including that file
    line_file_streamline_counts: Vec<usize>,

    // ORIGINAL SOURCE DATA (preserved for re-selection after filtering):
    // Line starts from the original full dataset, never modified after initial load
    original_line_starts: Vec<u32>,

    // LineFile boundaries from the original full dataset
    original_line_file_boundaries: Vec<u32>,

    // Cumulative streamline counts from the original full dataset
    original_line_file_streamline_counts: Vec<usize>,

    // Original vertex data stored on CPU for streamline selection, organized per LineFile
    // This allows extraction of a single streamline by global index
    original_cpu_vertices_by_file: Vec<Vec<Vec4>>,

    // ORIGINAL DATA (preserved for UI and re-selection after filtering):
    // The total number of streamlines in the original dataset (before any filtering).
    // Used by the UI to determine the slider range for streamline index selection.
    original_n_streamlines: usize,

    // Original settings (preserved for reset after single-streamline selection)
    original_settings: Vec<LineSettings>,

    // Original scalar data preserved on CPU for restoration after reset.
    // Maps bundle/line index to optional scalar values (only present if set_scalar was called).
    original_scalars: Vec<Option<Vec<f32>>>,

    // Original radius taper values preserved for restoration after reset.
    // Contains the per-vertex radius_scale values computed from USE_TAPER/REVERSE_TAPER.
    original_radius_scale: Vec<f32>,

    // Current vertex data on CPU (for rendering when single-streamline mode is active),
    // organized per LineFile. Initially set to original data, then updated when filtering.
    cpu_vertices_by_file: Vec<Vec<Vec4>>,

    // Acceleration structure for tractography ray tracing. Volume-sized, so
    // rebuilt via `resize` when `settings.volume` / `settings.index_buffer_size`
    // change rather than when a new line file is loaded.
    occupancy: OccupancyBuffer,
    voxel_index: VoxelIndexBuffer,

    colormap_view: TextureView,

    binding_prepare: BindGroup,
    binding_render: BindGroup,
    // Bind group for voxelization (occupancy & populate): same layout as
    // `binding_render` but with `radius_scale` at binding 7 instead of `scalar`.
    binding_voxelize: BindGroup,
    // The single merged group for the ray-marcher (`render/trace.wgsl`). Kept
    // separate from `binding_render` because the voxelization compute pipelines
    // bind `binding_render` next to `VoxelIndexBuffer::layout_write`, and folding
    // the acceleration-structure storage buffers in there would exceed
    // `max_storage_buffers_per_shader_stage` (10, the WebGPU/Chrome limit).
    // `None` only during `new` construction, before the first `trace_binding`.
    binding_trace: Option<BindGroup>,

    n_vertices: u32,
}

impl LineBuffer {
    pub fn new(gpu: &Gpu, files: &[LineFile], colormap: &Colormap, settings: &Settings) -> Self {
        let label = Some(type_name::<Self>());

        // Captured before the local `settings: Vec<LineSettings>` below shadows
        // the `&Settings` parameter.
        let volume = settings.volume;
        let index_buffer_size = settings.index_buffer_size;

        let global_settings = GlobalLineSettings {
            selected: Some(false),
            visible: true,
            color_mode: LineColorMode::Tangent,
            color: [255, 255, 255],
        };

        let bounds = Bounds::from_bounds(&files.iter().map(|file| *file.bounds()).collect_vec());

        let offsets: Vec<u64> = files
            .iter()
            .map(|file| file.lines().iter().flatten().count() as u64)
            .scan(0u64, |sum, x| {
                *sum += x;
                Some(*sum - x)
            })
            .collect();

        let settings: Vec<LineSettings> = zip(files, offsets)
            .map(|(line, offset)| LineSettings {
                name: line.name().to_owned(),
                offset,
                color: RandomColor {
                    luminosity: Some(Luminosity::Bright),
                    ..Default::default()
                }
                .seed(
                    line.name()
                        .to_lowercase()
                        .replace("_right", "")
                        .replace("_left", "")
                        .replace("_r", "")
                        .replace("_l", "")
                        .replace("right_", "")
                        .replace("left_", "")
                        .replace("l_", "")
                        .replace("r_", ""),
                )
                .clone()
                .into_rgb_array(),
                selected: false,
                visible: true,
                color_mode: LineColorMode::Tangent,
                colormap: ColormapSelection::Viridis,
                crop_start: 0.0,
                crop_end: 1.0,
                crop: true,
            })
            .collect();

        let settings_buffer: Vec<LineSettingsBuffer> =
            settings.iter().map(|setting| setting.to_buffer()).collect();

        // Store vertices per LineFile for global streamline selection
        let cpu_vertices_by_file: Vec<Vec<Vec4>> = files
            .iter()
            .map(|file| file.lines().iter().flatten().copied().collect())
            .collect();

        // Flatten all vertices for GPU buffer
        let vertices: Vec<Vec4> = files
            .iter()
            .flat_map(|file| file.lines())
            .flatten()
            .copied()
            .collect();

        let vertex_counts: Vec<u32> = files
            .iter()
            .flat_map(|file| file.lines().iter().map(|vertices| vertices.len() as u32))
            .collect();

        let n_vertices = vertices.len() as u32;
        let n_segments: u32 = vertex_counts
            .iter()
            .map(|count| count.saturating_sub(1))
            .sum();

        let line_ids: Vec<u32> = vertex_counts
            .iter()
            .enumerate()
            .flat_map(|(id, &count)| std::iter::repeat_n(id as u32, count as usize))
            .collect();

        let line_starts: Vec<u32> = std::iter::once(0)
            .chain(vertex_counts.iter().scan(0u32, |sum, x| {
                *sum += x;
                Some(*sum)
            }))
            .collect();

        // Compute cumulative vertex counts per LineFile for global-to-local index mapping
        // This stores the running total of vertices, which helps map global streamline
        // indices back to the correct LineFile
        let line_file_boundaries: Vec<u32> = files
            .iter()
            .map(|file| file.lines().iter().map(|line| line.len() as u32).sum::<u32>())
            .scan(0u32, |sum, x| {
                *sum += x;
                Some(*sum)
            })
            .collect();

        // Compute cumulative streamline counts per file for global-to-local streamline index mapping
        // Each entry is the running total of streamlines up to and including that file
        let line_file_streamline_counts: Vec<usize> = files
            .iter()
            .map(|file| file.lines().len())
            .scan(0usize, |sum, x| {
                *sum += x;
                Some(*sum)
            })
            .collect();

        // Store the original total streamline count for UI purposes
        // This is the total across all LineFiles, computed from line_file_streamline_counts
        let original_n_streamlines = line_file_streamline_counts.last().copied().unwrap_or(0);

        // Toggle: true = per-streamline taper, false = uniform 1.0
        const USE_TAPER: bool = false;
        // Toggle: true = reverse taper direction (3.0 -> 0.2), false = normal (0.2 -> 3.0)
        const REVERSE_TAPER: bool = true;

        let radius_values = if USE_TAPER {
            // Per-streamline taper using line_starts for iteration
            let mut values = vec![1.0f32; n_vertices as usize];
            for i in 0..line_starts.len().saturating_sub(1) {
                let start = line_starts[i] as usize;
                let end = line_starts[i + 1] as usize;
                let n = end - start;
                if n == 0 {
                    continue;
                }
                if n == 1 {
                    values[start] = 1.0;
                    continue;
                }
                for j in 0..n {
                    let t = j as f32 / (n - 1) as f32;
                    let scale = if REVERSE_TAPER {
                        3.0 - 2.8 * t
                    } else {
                        0.2 + 2.8 * t
                    };
                    values[start + j] = scale;
                }
            }
            values
        } else {
            vec![1.0f32; n_vertices as usize]
        };

        // Preserve original radius values for restoration after selection reset
        let original_radius_scale = radius_values.clone();

        let raw_vertices = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        let line_ids = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&line_ids),
            usage: BufferUsages::STORAGE,
        });

        let line_starts_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&line_starts),
            usage: BufferUsages::STORAGE,
        });

        let length = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::bytes_of(&n_segments),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        let offset = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let vertices = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::VERTEX | BufferUsages::STORAGE,
        });

        let indices = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: (n_segments as u64 * 8).max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let scalar = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: vertices.size() / 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let radius_scale = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&radius_values),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        // Compute materials: per-vertex bundle (file) index.
        // Each vertex gets assigned the bundle index it belongs to, which is used
        // to index into the settings buffer in the shader.
        let materials: Vec<u32> = files
            .iter()
            .enumerate()
            .flat_map(|(file_idx, file)| {
                let vertex_count = file.lines().iter().map(|line| line.len()).sum::<usize>();
                std::iter::repeat_n(file_idx as u32, vertex_count)
            })
            .collect();

        let materials = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&materials),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        let transform = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::bytes_of(&bounds.transform().inverse()),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let settings_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&settings_buffer),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        let binding_prepare = gpu.binding(
            "LinePrepare",
            &Self::layout_prepare(gpu),
            vec![
                indices.as_entire_binding(),
                vertices.as_entire_binding(),
                length.as_entire_binding(),
                materials.as_entire_binding(),
                settings_buffer.as_entire_binding(),
                raw_vertices.as_entire_binding(),
                line_ids.as_entire_binding(),
                line_starts_buffer.as_entire_binding(),
                transform.as_entire_binding(),
            ],
        );

        let colormap_view = colormap
            .texture()
            .create_view(&TextureViewDescriptor::default());

        let binding_render = gpu.binding(
            "LineRender",
            &Self::layout_render(gpu),
            vec![
                indices.as_entire_binding(),
                vertices.as_entire_binding(),
                length.as_entire_binding(),
                offset.as_entire_binding(),
                materials.as_entire_binding(),
                settings_buffer.as_entire_binding(),
                transform.as_entire_binding(),
                scalar.as_entire_binding(),
                BindingResource::TextureView(&colormap_view),
            ],
        );

        let binding_voxelize = gpu.binding(
            "LineVoxelize",
            &Self::layout_render(gpu),
            vec![
                indices.as_entire_binding(),
                vertices.as_entire_binding(),
                length.as_entire_binding(),
                offset.as_entire_binding(),
                materials.as_entire_binding(),
                settings_buffer.as_entire_binding(),
                transform.as_entire_binding(),
                radius_scale.as_entire_binding(),
                BindingResource::TextureView(&colormap_view),
            ],
        );

        let occupancy = OccupancyBuffer::new(gpu, volume);
        let voxel_index = VoxelIndexBuffer::new(gpu, volume, index_buffer_size);

        let mut line = Self {
            global_settings,
            settings: settings.clone(),
            settings_buffer,
            bounds,

            vertices,
            indices,
            scalar,
            radius_scale,
            length,
            offset,

            materials,

            transform,

            // Clone for active use (will be replaced when selecting single streamline)
            line_starts: line_starts.clone(),
            line_file_boundaries: line_file_boundaries.clone(),
            line_file_streamline_counts: line_file_streamline_counts.clone(),

            // Preserve original source data for re-selection
            original_line_starts: line_starts,
            original_line_file_boundaries: line_file_boundaries,
            original_line_file_streamline_counts: line_file_streamline_counts,
            original_cpu_vertices_by_file: cpu_vertices_by_file.clone(),

            cpu_vertices_by_file,

            original_n_streamlines,

            // Preserve original settings for reset
            original_settings: settings,

            // Preserve original scalar data for restoration (empty at first, filled by set_scalar)
            original_scalars: vec![None; n_vertices as usize],

            // Preserve original radius taper values for restoration after selection reset
            original_radius_scale,

            occupancy,
            voxel_index,

            colormap_view,

            raw_vertices,
            line_ids,
            line_starts_buffer,

            binding_prepare,
            binding_render,
            binding_voxelize,
            binding_trace: None,

            n_vertices,
        };

        line.binding_trace = Some(line.trace_binding(gpu));
        line
    }

    /// Builds the merged ray-marcher bind group (`layout_trace`): line geometry
    /// buffers, colormap, and the tractography acceleration structure
    /// (occupancy / voxel index). Used by `new` and `resize`.
    fn trace_binding(&self, gpu: &Gpu) -> BindGroup {
        gpu.device().create_bind_group(&BindGroupDescriptor {
            label: Some("LineTrace"),
            layout: &Self::layout_trace(gpu),
            entries: &[
                vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: self.indices.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: self.vertices.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: self.length.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: self.offset.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: self.materials.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: self.settings_buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 6,
                        resource: self.transform.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 7,
                        resource: self.scalar.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 8,
                        resource: BindingResource::TextureView(&self.colormap_view),
                    },
                ],
                self.occupancy.pyramid().binding_entries(9),
                self.occupancy.count().binding_entries(11),
                // LINE_RADIUS_SCALE at binding 13
                vec![BindGroupEntry {
                    binding: 13,
                    resource: self.radius_scale.as_entire_binding(),
                }],
                vec![
                    BindGroupEntry {
                        binding: 14,
                        resource: self.voxel_index.offset().as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 15,
                        resource: self.voxel_index.index().as_entire_binding(),
                    },
                ],
            ]
            .concat(),
        })
    }

    /// Rebuilds the volume-sized acceleration structure (and the ray-marcher
    /// bind group that references it) after `settings.volume` or
    /// `settings.index_buffer_size` changed. Leaves the line geometry buffers
    /// (and `binding_render`, which doesn't reference the acceleration
    /// structure) untouched.
    pub fn resize(&mut self, gpu: &Gpu, settings: &Settings) {
        self.occupancy = OccupancyBuffer::new(gpu, settings.volume);
        self.voxel_index = VoxelIndexBuffer::new(gpu, settings.volume, settings.index_buffer_size);

        self.binding_trace = Some(self.trace_binding(gpu));
    }

    pub fn occupancy(&self) -> &OccupancyBuffer {
        &self.occupancy
    }

    pub fn voxel_index(&self) -> &VoxelIndexBuffer {
        &self.voxel_index
    }

    pub fn settings_global(&self) -> &GlobalLineSettings {
        &self.global_settings
    }

    pub fn settings_global_mut(&mut self) -> &mut GlobalLineSettings {
        &mut self.global_settings
    }

    pub fn settings(&self) -> &[LineSettings] {
        &self.settings
    }

    pub fn settings_mut(&mut self) -> &mut [LineSettings] {
        &mut self.settings
    }

    /// Updates original_settings to match current settings.
    /// Called when user changes color mode or other settings via UI.
    /// This ensures these changes are preserved across reset operations.
    pub fn sync_original_settings(&mut self) {
        self.original_settings = self.settings.clone();
    }

    pub fn bounds(&self) -> &Bounds {
        &self.bounds
    }

    pub fn binding_prepare(&self) -> &BindGroup {
        &self.binding_prepare
    }

    pub fn binding_render(&self) -> &BindGroup {
        &self.binding_render
    }

    pub fn binding_voxelize(&self) -> &BindGroup {
        &self.binding_voxelize
    }

    pub fn binding_trace(&self) -> &BindGroup {
        self.binding_trace.as_ref().unwrap()
    }

    pub fn clear_offset(&self, cmd: &mut CommandEncoder) {
        cmd.clear_buffer(&self.offset, 0, None);
    }

    pub fn clear_length(&self, cmd: &mut CommandEncoder) {
        cmd.clear_buffer(&self.length, 0, None);
    }

    pub fn update_settings(&self, gpu: &Gpu) {
        let settings_buffer: Vec<LineSettingsBuffer> = self
            .settings
            .iter()
            .map(|setting| setting.to_buffer())
            .collect();

        gpu.queue().write_buffer(
            &self.settings_buffer,
            0,
            bytemuck::cast_slice(&settings_buffer),
        );
    }

    pub fn set_transform(&self, gpu: &Gpu, transform: &Mat4) {
        gpu.queue()
            .write_buffer(&self.transform, 0, bytes_of(transform));
    }

    pub fn layout_prepare(gpu: &Gpu) -> BindGroupLayout {
        let storage = |binding, read_only| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        gpu.device()
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(type_name::<Self>()),
                entries: &[
                    storage(0, false), // Indices
                    storage(1, false), // Vertices
                    storage(2, false), // Length
                    storage(3, true),  // Material
                    storage(4, true),  // Settings
                    storage(5, true),  // Raw Vertices
                    storage(6, true),  // Line Ids
                    storage(7, true),  // Line Starts
                    // Transform
                    BindGroupLayoutEntry {
                        binding: 8,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            })
    }

    /// Line geometry + colormap, bound by the ray-marcher and the voxelization
    /// compute pipelines alike. The ray-marcher additionally needs the
    /// acceleration structure — see [`Self::layout_trace`].
    pub fn layout_render(gpu: &Gpu) -> BindGroupLayout {
        let visibility = ShaderStages::COMPUTE | ShaderStages::FRAGMENT;

        let buffer_read = BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let buffer_readwrite = BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        gpu.device()
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(type_name::<Self>()),
                entries: &Self::render_layout_entries(visibility, buffer_read, buffer_readwrite),
            })
    }

    /// The 0..8 entries shared by `layout_render` and `layout_trace`.
    fn render_layout_entries(
        visibility: ShaderStages,
        buffer_read: BindGroupLayoutEntry,
        buffer_readwrite: BindGroupLayoutEntry,
    ) -> [BindGroupLayoutEntry; 9] {
        [
            // Indices
            BindGroupLayoutEntry {
                binding: 0,
                ..buffer_read
            },
            // Vertices
            BindGroupLayoutEntry {
                binding: 1,
                ..buffer_read
            },
            // Length
            BindGroupLayoutEntry {
                binding: 2,
                ..buffer_read
            },
            // Offset
            BindGroupLayoutEntry {
                binding: 3,
                ..buffer_readwrite
            },
            // Material
            BindGroupLayoutEntry {
                binding: 4,
                ..buffer_read
            },
            // Settings
            BindGroupLayoutEntry {
                binding: 5,
                ..buffer_read
            },
            // Transform
            BindGroupLayoutEntry {
                binding: 6,
                visibility,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Scalar
            BindGroupLayoutEntry {
                binding: 7,
                ..buffer_read
            },
            // Colormap
            BindGroupLayoutEntry {
                binding: 8,
                visibility,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
        ]
    }

    /// The single merged bind group for the tractography ray-marcher
    /// (`render/trace.wgsl`): everything from `layout_render` (0..8) plus the
    /// occupancy textures (9..12), radius_scale at binding 13, and the
    /// voxel index `OFFSET` / `INDEX` buffers (14, 15), so the fragment shader
    /// needs only one group.
    ///
    /// Deliberately distinct from `layout_render`: the voxelization compute
    /// pipelines bind `layout_render` alongside `VoxelIndexBuffer::layout_write`,
    /// and folding these extra storage buffers in there would exceed
    /// `max_storage_buffers_per_shader_stage` (10) in the compute stage.
    pub fn layout_trace(gpu: &Gpu) -> BindGroupLayout {
        let visibility = ShaderStages::COMPUTE | ShaderStages::FRAGMENT;

        let buffer_read = BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let buffer_readwrite = BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        gpu.device()
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(type_name::<Self>()),
                entries: &[
                    Self::render_layout_entries(visibility, buffer_read, buffer_readwrite).to_vec(),
                    // Occupancy - Density (9, 10) / Count (11, 12)
                    MipTexture3D::<R32Float>::layout_entries(9),
                    MipTexture3D::<R32Uint>::layout_entries(11),
                    // LINE_RADIUS_SCALE at binding 13
                    vec![BindGroupLayoutEntry {
                        binding: 13,
                        visibility,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                    vec![
                        // Voxel index - Offset at binding 14
                        BindGroupLayoutEntry {
                            binding: 14,
                            ..buffer_read
                        },
                        // Voxel index - Index at binding 15
                        BindGroupLayoutEntry {
                            binding: 15,
                            ..buffer_read
                        },
                    ],
                ]
                .concat(),
            })
    }

    pub fn n_vertices(&self) -> u32 {
        self.n_vertices
    }

    pub fn radius_scale(&self) -> &Buffer {
        &self.radius_scale
    }

    pub fn line_starts(&self) -> &[u32] {
        &self.line_starts
    }

    /// Returns the total number of streamlines in the original dataset.
    /// This is used by the UI to determine the slider range for streamline
    /// index selection, and remains constant even after single-streamline
    /// filtering.
    pub fn original_n_streamlines(&self) -> usize {
        self.original_n_streamlines
    }

    /// Restores the full tractogram after single-streamline selection.
    /// Rebuilds all GPU buffers to contain the original complete dataset.
    pub fn reset_single_streamline_selection(&mut self, gpu: &Gpu) {
        // Restore from original data
        self.line_starts = self.original_line_starts.clone();
        self.line_file_boundaries = self.original_line_file_boundaries.clone();
        self.line_file_streamline_counts = self.original_line_file_streamline_counts.clone();
        self.cpu_vertices_by_file = self.original_cpu_vertices_by_file.iter().map(|v| v.clone()).collect();
        self.settings = self.original_settings.clone();

        // Recompute n_vertices from original flattened vertices
        let all_vertices: Vec<Vec4> = self.original_cpu_vertices_by_file
            .iter()
            .flat_map(|file| file.iter().copied())
            .collect();
        self.n_vertices = all_vertices.len() as u32;

        // Recreate GPU buffers with full data
        let label = Some(type_name::<Self>());

        let vertices = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&all_vertices),
            usage: BufferUsages::VERTEX | BufferUsages::STORAGE,
        });

        // Compute per-line vertex counts from original_line_starts boundaries
        let vertex_counts: Vec<u32> = self.original_line_starts
            .windows(2)
            .map(|w| w[1] - w[0])
            .collect();

        let n_segments: u32 = vertex_counts
            .iter()
            .map(|count| count.saturating_sub(1))
            .sum();

        let line_ids: Vec<u32> = vertex_counts
            .iter()
            .enumerate()
            .flat_map(|(id, &count)| std::iter::repeat_n(id as u32, count as usize))
            .collect();

        let indices = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: (n_segments as u64 * 8).max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let scalar = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: (self.n_vertices as u64 * 4).max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Restore original radius taper values (preserved during initial load)
        let radius_scale = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&self.original_radius_scale),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        // Compute materials: per-vertex bundle (file) index.
        // Each vertex gets assigned the bundle index it belongs to, which is used
        // to index into the settings buffer in the shader.
        let materials_data: Vec<u32> = self.original_cpu_vertices_by_file
            .iter()
            .enumerate()
            .flat_map(|(file_idx, vertices)| {
                std::iter::repeat_n(file_idx as u32, vertices.len())
            })
            .collect();

        let materials = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&materials_data),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        let n_segments_u32 = n_segments;
        let length = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::bytes_of(&n_segments_u32),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        let offset = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let raw_vertices = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&all_vertices),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        // Rebuild settings buffer for all lines using ORIGINAL settings
        // This preserves the original color_mode values (e.g., Scalar with a=255)
        // which were set on initial load, rather than using potentially-modified
        // self.settings which may have different color_mode after selection/filtering.
        let settings_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&self.original_settings.iter().map(|s| s.to_buffer()).collect::<Vec<_>>()),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        // Create line_ids and line_starts buffers for full dataset
        let line_ids_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&line_ids),
            usage: BufferUsages::STORAGE,
        });
        let line_starts_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&self.line_starts),
            usage: BufferUsages::STORAGE,
        });

        // Drop old buffers
        self.vertices.destroy();
        self.indices.destroy();
        self.scalar.destroy();
        self.radius_scale.destroy();
        self.length.destroy();
        self.offset.destroy();
        self.materials.destroy();
        self.settings_buffer.destroy();
        self.raw_vertices.destroy();
        self.line_ids.destroy();
        self.line_starts_buffer.destroy();

        // Update struct with restored data
        self.vertices = vertices;
        self.indices = indices;
        self.scalar = scalar;
        self.radius_scale = radius_scale;
        self.length = length;
        self.offset = offset;
        self.materials = materials;
        self.settings_buffer = settings_buffer;
        self.raw_vertices = raw_vertices;
        self.line_ids = line_ids_buffer;
        self.line_starts_buffer = line_starts_buffer;

        // Restore scalar data that was written via set_scalar()
        // The scalar buffer is per-vertex, but scalar values are typically
        // set per-line and replicated across that line's vertices.
        for (offset, values) in self.original_scalars.iter().enumerate() {
            if let Some(vals) = values {
                gpu.queue().write_buffer(
                    &self.scalar,
                    (offset * 4) as u64,  // byte offset (each f32 is 4 bytes)
                    bytemuck::cast_slice(vals),
                );
            }
        }

        // Recreate bind groups
        self.binding_prepare = gpu.binding(
            "LinePrepare",
            &Self::layout_prepare(gpu),
            vec![
                self.indices.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.length.as_entire_binding(),
                self.materials.as_entire_binding(),
                self.settings_buffer.as_entire_binding(),
                self.raw_vertices.as_entire_binding(),
                self.line_ids.as_entire_binding(),
                self.line_starts_buffer.as_entire_binding(),
                self.transform.as_entire_binding(),
            ],
        );

        let colormap_view = self.colormap_view.clone();
        self.binding_render = gpu.binding(
            "LineRender",
            &Self::layout_render(gpu),
            vec![
                self.indices.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.length.as_entire_binding(),
                self.offset.as_entire_binding(),
                self.materials.as_entire_binding(),
                self.settings_buffer.as_entire_binding(),
                self.transform.as_entire_binding(),
                self.scalar.as_entire_binding(),
                BindingResource::TextureView(&colormap_view),
            ],
        );

        self.binding_voxelize = gpu.binding(
            "LineVoxelize",
            &Self::layout_render(gpu),
            vec![
                self.indices.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.length.as_entire_binding(),
                self.offset.as_entire_binding(),
                self.materials.as_entire_binding(),
                self.settings_buffer.as_entire_binding(),
                self.transform.as_entire_binding(),
                self.radius_scale.as_entire_binding(),
                BindingResource::TextureView(&colormap_view),
            ],
        );

        self.binding_trace = Some(self.trace_binding(gpu));
    }

    pub fn set_scalar(&mut self, gpu: &Gpu, scalar: TrackScalarFile) {
        // Extract filename stem by removing .fa extension for exact matching
        // e.g., "bundle_10.fa" -> "bundle_10"
        let scalar_stem = scalar.name()
            .strip_suffix(".fa")
            .unwrap_or(scalar.name());

        if let Some(line) = self
            .settings
            .iter_mut()
            .find(|x| x.name == scalar_stem)
        {
            let offset = line.offset as usize;
            let values = scalar.values().to_vec();

            // Write to GPU buffer
            gpu.queue()
                .write_buffer(&self.scalar, (offset * 4) as u64, cast_slice(&values));

            // Store on CPU for later restoration
            if offset < self.original_scalars.len() {
                self.original_scalars[offset] = Some(values);
            }

            // Also update original_settings for color_mode restoration after reset
            if let Some(orig_line) = self.original_settings.iter_mut().find(|x| x.name == scalar_stem) {
                orig_line.color_mode = LineColorMode::Scalar;
            }

            line.color_mode = LineColorMode::Scalar
        }
    }

    // TEMPORARY DEBUGGING: Single streamline isolation for rounded-cone/variable-radius investigation.
    /// Selects a single streamline by global index and rebuilds all buffers to contain only that streamline.
    /// Useful for controlled visual testing of individual streamlines.
    /// Supports global indexing across multiple LineFiles (bundles).
    ///
    /// Parameters:
    /// - `streamline_index`: Global zero-based index across all LineFiles
    /// - `use_taper`: Whether to apply per-streamline taper (false = uniform 1.0)
    /// - `reverse_taper`: If taper is enabled, whether to use reverse taper (3.0→0.2) or normal (0.2→3.0)
    pub fn select_single_streamline(&mut self, gpu: &Gpu, streamline_index: usize, use_taper: bool, reverse_taper: bool) {
        // Validate global streamline index against the ORIGINAL dataset size
        // (not the potentially-filtered current data)
        if streamline_index >= self.original_n_streamlines {
            log::warn!("streamline_index {} out of range (max {})", streamline_index, self.original_n_streamlines.saturating_sub(1));
            return;
        }

        let (file_idx, local_streamline_idx) = self.find_linefile_for_streamline_original(streamline_index);

        // Use original CPU vertex data for extraction (not the potentially-filtered current data)
        let file = &self.original_cpu_vertices_by_file[file_idx];

        // Get the vertices for this streamline from the original LineFile
        let local_start = self.original_line_starts[local_streamline_idx] as usize;
        let local_end = self.original_line_starts[local_streamline_idx + 1] as usize;
        let vertices_slice = &file[local_start..local_end];
        let n_vertices = vertices_slice.len();

        if n_vertices < 2 {
            log::warn!("Streamline {} has only {} vertices, need at least 2", streamline_index, n_vertices);
            return;
        }

        let n_segments = n_vertices.saturating_sub(1);
        let label = Some(type_name::<Self>());

        // Create new buffers for this single streamline
        let vertices = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(vertices_slice),
            usage: BufferUsages::VERTEX | BufferUsages::STORAGE,
        });

        let n_segments_u32 = n_segments as u32;
        let length = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::bytes_of(&n_segments_u32),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        let offset = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let scalar = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: (n_vertices as u64 * 4).max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create radius_scale for this single streamline
        let radius_values = if use_taper {
            let mut values = vec![1.0f32; n_vertices];
            if n_vertices == 1 {
                values[0] = 1.0;
            } else {
                for j in 0..n_vertices {
                    let t = j as f32 / (n_vertices - 1) as f32;
                    let scale = if reverse_taper {
                        3.0 - 2.8 * t
                    } else {
                        0.2 + 2.8 * t
                    };
                    values[j] = scale;
                }
            }
            values
        } else {
            vec![1.0f32; n_vertices]
        };

        let radius_scale = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&radius_values),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        // Materials (all 0 since only one streamline)
        let materials = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&vec![0u32; n_vertices]),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        // Settings buffer for the single streamline
        // Use original settings to ensure we have the correct settings regardless
        // of which file the streamline comes from (self.settings is truncated after
        // first selection, which would cause out-of-bounds panic on subsequent selections)
        let mut settings = self.original_settings[file_idx].clone();
        settings.offset = 0;  // Now starts at 0 since it's the only streamline
        let settings_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&[settings.to_buffer()]),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        // Indices buffer for the single streamline
        let indices = gpu.device().create_buffer(&BufferDescriptor {
            label,
            size: (n_segments_u32 as u64 * 8).max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Recreate raw_vertices with just this streamline's data
        let raw_vertices = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(vertices_slice),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        // Drop old buffers before replacing them to avoid GPU memory leaks
        self.vertices.destroy();
        self.indices.destroy();
        self.scalar.destroy();
        self.radius_scale.destroy();
        self.length.destroy();
        self.offset.destroy();
        self.materials.destroy();
        self.settings_buffer.destroy();
        self.raw_vertices.destroy();
        self.line_ids.destroy();
        self.line_starts_buffer.destroy();

        // Create line_ids and line_starts buffers for single streamline
        let line_ids_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&[0u32]),
            usage: BufferUsages::STORAGE,
        });
        let line_starts_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytemuck::cast_slice(&[0u32, n_vertices as u32]),
            usage: BufferUsages::STORAGE,
        });

        // Update the struct with new buffers
        self.vertices = vertices;
        self.indices = indices;
        self.scalar = scalar;
        self.radius_scale = radius_scale;
        self.length = length;
        self.offset = offset;
        self.materials = materials;
        self.settings_buffer = settings_buffer;
        self.raw_vertices = raw_vertices;
        self.line_ids = line_ids_buffer;
        self.line_starts_buffer = line_starts_buffer;
        // Truncate settings to single element to match the single-element settings_buffer
        // This prevents update_settings() from writing too much data to the buffer
        self.settings = vec![settings];
        self.n_vertices = n_vertices as u32;
        self.line_starts = vec![0, n_vertices as u32];
        self.line_file_boundaries = vec![0, n_vertices as u32];
        // Update to reflect single streamline state for consistency
        self.line_file_streamline_counts = vec![1];
        // Flatten the single streamline's vertices for the new layout
        self.cpu_vertices_by_file = vec![vertices_slice.to_vec()];

        // Recreate bind groups
        self.binding_prepare = gpu.binding(
            "LinePrepare",
            &Self::layout_prepare(gpu),
            vec![
                self.indices.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.length.as_entire_binding(),
                self.materials.as_entire_binding(),
                self.settings_buffer.as_entire_binding(),
                self.raw_vertices.as_entire_binding(),
                self.line_ids.as_entire_binding(),
                self.line_starts_buffer.as_entire_binding(),
                self.transform.as_entire_binding(),
            ],
        );

        let colormap_view = self.colormap_view.clone();
        self.binding_render = gpu.binding(
            "LineRender",
            &Self::layout_render(gpu),
            vec![
                self.indices.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.length.as_entire_binding(),
                self.offset.as_entire_binding(),
                self.materials.as_entire_binding(),
                self.settings_buffer.as_entire_binding(),
                self.transform.as_entire_binding(),
                self.scalar.as_entire_binding(),
                BindingResource::TextureView(&colormap_view),
            ],
        );

        self.binding_voxelize = gpu.binding(
            "LineVoxelize",
            &Self::layout_render(gpu),
            vec![
                self.indices.as_entire_binding(),
                self.vertices.as_entire_binding(),
                self.length.as_entire_binding(),
                self.offset.as_entire_binding(),
                self.materials.as_entire_binding(),
                self.settings_buffer.as_entire_binding(),
                self.transform.as_entire_binding(),
                self.radius_scale.as_entire_binding(),
                BindingResource::TextureView(&colormap_view),
            ],
        );

        self.binding_trace = Some(self.trace_binding(gpu));
    }

    /// Maps a global streamline index to the corresponding LineFile and local streamline index within that file.
    /// Uses the ORIGINAL (unfiltered) source data. Used by select_single_streamline() to ensure
    /// we can always re-select from the original dataset regardless of current filtering state.
    fn find_linefile_for_streamline_original(&self, global_streamline_idx: usize) -> (usize, usize) {
        // Use original_line_file_streamline_counts to find which file contains the target streamline
        for (file_idx, &cumulative_count) in self.original_line_file_streamline_counts.iter().enumerate() {
            if global_streamline_idx < cumulative_count {
                // Found the file - compute local index within this file
                let local_idx = if file_idx == 0 {
                    global_streamline_idx
                } else {
                    global_streamline_idx - self.original_line_file_streamline_counts[file_idx - 1]
                };
                return (file_idx, local_idx);
            }
        }

        // Fallback: return last file, last streamline
        let n_files = self.original_line_file_streamline_counts.len();
        if n_files > 0 {
            let last_file = n_files - 1;
            let local_idx = if last_file == 0 {
                0
            } else {
                global_streamline_idx - self.original_line_file_streamline_counts[last_file - 1]
            };
            (last_file, local_idx)
        } else {
            (0, 0)
        }
    }
}

impl Drop for LineBuffer {
    fn drop(&mut self) {
        self.vertices.destroy();
        self.indices.destroy();
        self.scalar.destroy();
        self.radius_scale.destroy();
        self.length.destroy();
        self.offset.destroy();
        self.materials.destroy();
        self.settings_buffer.destroy();
        self.raw_vertices.destroy();
        self.line_ids.destroy();
        self.line_starts_buffer.destroy();
    }
}
