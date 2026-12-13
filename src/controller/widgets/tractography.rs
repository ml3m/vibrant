use egui::{Align, ComboBox, Frame, Layout, Margin, ScrollArea, Ui};
use strum::IntoEnumIterator;

use crate::{
    asset::{
        colormap::ColormapSelection,
        line::{LineBuffer, LineColorMode},
    },
    controller::{
        components::UIComponents, icons, settings::Settings, widgets::util::UiResponseExtensions,
    },
    gpu::Gpu,
    util::{ResponseExtentions, Tracked},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SingleStreamlineMode {
    Off,
    Uniform,      // 1.0 -> 1.0
    NormalTaper,  // 0.2 -> 3.0
    ReverseTaper, // 3.0 -> 0.2
}

impl SingleStreamlineMode {
    const ALL: [SingleStreamlineMode; 4] = [
        SingleStreamlineMode::Off,
        SingleStreamlineMode::Uniform,
        SingleStreamlineMode::NormalTaper,
        SingleStreamlineMode::ReverseTaper,
    ];

    fn label(&self) -> &'static str {
        match self {
            SingleStreamlineMode::Off => "Off (All Streamlines)",
            SingleStreamlineMode::Uniform => "Uniform (1.0→1.0)",
            SingleStreamlineMode::NormalTaper => "Normal Taper (0.2→3.0)",
            SingleStreamlineMode::ReverseTaper => "Reverse Taper (3.0→0.2)",
        }
    }
}

#[derive(Debug)]
pub struct TractographyWidget {
    changed: bool,
    visible: bool,
    single_streamline_mode: SingleStreamlineMode,
    single_streamline_index: usize,
    /// Tracks whether the mode changed to Off (triggers auto-reset of single-streamline selection)
    prev_mode_was_off: bool,
}

impl Tracked for TractographyWidget {
    fn track(&mut self) {
        self.changed = true;
    }
}

impl Default for TractographyWidget {
    fn default() -> Self {
        Self::new()
    }
}

impl TractographyWidget {
    const LINE_COLOR_MODE_HELP: &str = "\
How streamlines in this bundle are coloured:

Tangent — direction-encoded RGB (red = L/R, green = A/P, blue = I/S).
Color — one flat colour for the whole bundle.
Scalar — values from the matching .tsf file, mapped through a colormap (e.g. FA).";

    pub fn new() -> Self {
        Self {
            visible: true,
            changed: false,
            single_streamline_mode: SingleStreamlineMode::Off,
            single_streamline_index: 0,
            prev_mode_was_off: true, // Initially Off, so no transition to trigger
        }
    }

    pub fn show(&mut self, ui: &mut Ui, gpu: &Gpu, lines: &mut Option<LineBuffer>, settings: &mut Settings) {
        // TEMPORARY DEBUGGING: Single streamline selection for rounded-cone/variable-radius investigation.
        // Allows testing three taper configurations: Uniform (1.0→1.0), Normal Taper (0.2→3.0), Reverse Taper (3.0→0.2).
        let Some(lines) = lines else {
            ui.vertical_centered(|ui| {
                ui.weak("Open .tck files using the [📂 open] button");
            });
            return;
        };

        // Right-inset to match the 6px `inner_margin` that `ui.frame` (used
        // below, per line) applies on every side - otherwise this row's
        // right-aligned buttons sit 6px further right than the per-line ones.
        Frame::NONE
            .inner_margin(Margin {
                right: 6,
                ..Margin::ZERO
            })
            .show(ui, |ui| {
                // `Align::Min` (not `Center`): the dock tab body's `ui` is
                // pre-expanded to the leaf's full height, so a `Center`-aligned
                // horizontal layout would seed its row at the vertical middle of
                // that whole height instead of right after the previous content.
                ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                    if ui
                        .toggle_visible(&mut lines.settings_global_mut().visible)
                        .clicked()
                    {
                        let visible = lines.settings_global_mut().visible;

                        for line in lines.settings_mut() {
                            line.visible = visible;
                        }

                        self.track();
                    }

                    if ui
                        .selectable_label(settings.line_crop, icons::regular::CROP)
                        .on_hover_text("Let the slicing planes cut every bundle")
                        .clicked()
                    {
                        settings.line_crop = !settings.line_crop;

                        for line in lines.settings_mut() {
                            line.crop = settings.line_crop;
                        }

                        self.track();
                    }

                    let mut color_mode_clicked = false;

                    ComboBox::from_id_salt("LineGlobalColorMode")
                        .selected_text(format!("{:?}", lines.settings_global_mut().color_mode))
                        .show_ui(ui, |ui| {
                            for mode in LineColorMode::iter() {
                                color_mode_clicked |= ui
                                    .selectable_value(
                                        &mut lines.settings_global_mut().color_mode,
                                        mode,
                                        format!("{:?}", mode),
                                    )
                                    .clicked();
                            }
                        })
                        .response
                        .help("Line Color Mode", Self::LINE_COLOR_MODE_HELP);

                    if color_mode_clicked {
                        let color_mode = lines.settings_global_mut().color_mode;

                        for line in lines.settings_mut() {
                            line.color_mode = color_mode;
                        }

                        // Keep original_settings in sync so the choice survives
                        // reset_single_streamline_selection().
                        lines.sync_original_settings();

                        self.track();
                    };

                    if lines.settings_global_mut().color_mode == LineColorMode::Color
                        && ui
                            .color_edit_button_srgb(&mut lines.settings_global_mut().color)
                            .on_hover_text("Flat colour for every bundle.")
                            .changed()
                    {
                        let color = lines.settings_global_mut().color;

                        for line in lines.settings_mut() {
                            line.color = color;
                        }

                        // Keep original_settings in sync so the choice survives
                        // reset_single_streamline_selection().
                        lines.sync_original_settings();

                        self.track();
                    }
                });
            });

            // Single Streamline Selection for controlled visual testing
            ui.separator();
            ui.collapse("Single Streamline Selection", false, |ui| {
                // Use original streamline count for the slider range, not the potentially-filtered count
                let n_streamlines = lines.original_n_streamlines();

                if n_streamlines == 0 {
                    ui.weak("No streamlines loaded");
                } else {
                    // Mode selector
                    ComboBox::from_id_salt("SingleStreamlineMode")
                        .selected_text(self.single_streamline_mode.label())
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for mode in SingleStreamlineMode::ALL {
                                ui.selectable_value(
                                    &mut self.single_streamline_mode,
                                    mode,
                                    mode.label(),
                                )
                                .on_hover_text(match mode {
                                    SingleStreamlineMode::Off => "Show all streamlines normally",
                                    SingleStreamlineMode::Uniform => "Show one streamline with uniform radius (1.0→1.0)",
                                    SingleStreamlineMode::NormalTaper => "Show one streamline with normal taper (0.2→3.0)",
                                    SingleStreamlineMode::ReverseTaper => "Show one streamline with reverse taper (3.0→0.2)",
                                });
                            }
                        })
                        .response
                        .help("Single Streamline Mode", "Select a single streamline to display with a specific taper configuration for visual debugging.");

                    // Auto-reset when mode changes to Off (user switches to normal rendering)
                    let mode_is_off = self.single_streamline_mode == SingleStreamlineMode::Off;
                    if mode_is_off && !self.prev_mode_was_off {
                        // Mode just changed from non-Off to Off - trigger reset
                        lines.reset_single_streamline_selection(gpu);
                        self.track();
                    }
                    self.prev_mode_was_off = mode_is_off;

                    // Streamline index selector (only shown when not Off)
                    if self.single_streamline_mode != SingleStreamlineMode::Off {
                        ui.add(
                            egui::DragValue::new(&mut self.single_streamline_index)
                                .range(0..=(n_streamlines.saturating_sub(1)))
                                .speed(1)
                                .prefix("Streamline #")
                        )
                        .on_hover_text("Index of the streamline to isolate (0-based)");

                        if ui.button("Apply").clicked() {
                            let use_taper = self.single_streamline_mode != SingleStreamlineMode::Uniform;
                            let reverse_taper = self.single_streamline_mode == SingleStreamlineMode::ReverseTaper;
                            lines.select_single_streamline(gpu, self.single_streamline_index, use_taper, reverse_taper);
                            self.track();
                        }

                        ui.weak(format!("Total streamlines: {}", n_streamlines));
                    } else {
                        // Mode is Off - show a "Reset" button to restore the full tractogram
                        if ui.button("Reset").clicked() {
                            lines.reset_single_streamline_selection(gpu);
                            self.track();
                        }
                    }
                }
            });

        ScrollArea::new([false, true]).show(ui, |ui| {
            let mut bundle_settings_changed = false;
            for line in lines.settings_mut() {
                // Store original values to detect changes
                let original_color_mode = line.color_mode;
                let original_color = line.color;
                let original_colormap = line.colormap;

                ui.frame(|ui| {
                    let response = ui.collapse(&line.name, false, |_| {});

                    ui.inline(&response, |ui| {
                        ui.toggle_visible(&mut line.visible).track(self);

                        ui.toggle(
                            icons::regular::CROP,
                            "Let the slicing planes cut this bundle along with the volumes.",
                            &mut line.crop,
                        )
                        .track(self);

                        ComboBox::from_id_salt(format!("{}_LineColorMode", line.name))
                            .selected_text(format!("{:?}", line.color_mode))
                            .show_ui(ui, |ui| {
                                for mode in LineColorMode::iter() {
                                    ui.selectable_value(
                                        &mut line.color_mode,
                                        mode,
                                        format!("{:?}", mode),
                                    )
                                    .track(self);
                                }
                            })
                            .response
                            .help("Line Color Mode", Self::LINE_COLOR_MODE_HELP);

                        if line.color_mode == LineColorMode::Color {
                            ui.color_edit_button_srgb(&mut line.color)
                                .on_hover_text("Flat colour for this bundle in \"Color\" mode.")
                                .track(self);
                        }

                        if line.color_mode == LineColorMode::Scalar {
                            ComboBox::from_id_salt(format!("{}_LineColormap", line.name))
                                .selected_text(format!("{:?}", line.colormap))
                                .show_ui(ui, |ui| {
                                    for map in ColormapSelection::iter() {
                                        ui.selectable_value(
                                            &mut line.colormap,
                                            map,
                                            format!("{:?}", map),
                                        )
                                        .track(self);
                                    }
                                })
                                .response
                                .on_hover_text(
                                    "Colormap for this bundle's track-scalar \
                                     (.tsf) values, e.g. FA or MD.",
                                );
                        }
                    });
                });

                // Check if any relevant setting changed
                if line.color_mode != original_color_mode
                    || line.color != original_color
                    || line.colormap != original_colormap
                {
                    bundle_settings_changed = true;
                }
            }

            // Sync original_settings after all changes are applied
            if bundle_settings_changed {
                lines.sync_original_settings();
            }
        });
    }

    pub fn visible(&self) -> bool {
        self.visible
    }

    pub fn changed(&self) -> bool {
        self.changed
    }

    pub fn reset_changed(&mut self) {
        self.changed = false;
    }
}
