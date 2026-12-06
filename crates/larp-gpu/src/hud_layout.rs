//! Experimental minimap placement and scale, applied before HUD composition.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

static EDGES: AtomicBool = AtomicBool::new(false);
static SCALE: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static LIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_STAGE: AtomicU64 = AtomicU64::new(0);

pub fn enable_live(stage: (u32, u32)) {
    set_active_virtual_size(stage);
    LIVE.store(true, Ordering::Release);
}

pub fn live() -> bool {
    LIVE.load(Ordering::Acquire)
}

pub fn set_active_virtual_size(stage: (u32, u32)) {
    ACTIVE_STAGE.store(u64::from(stage.0) | u64::from(stage.1) << 32, Ordering::Release);
}

pub fn active_virtual_size() -> Option<(u32, u32)> {
    let value = ACTIVE_STAGE.load(Ordering::Acquire);
    (value != 0).then_some((value as u32, (value >> 32) as u32))
}

pub fn ask_placement(value: f64) {
    EDGES.store(value == 1.0, Ordering::Relaxed);
}

pub fn ask_scale(value: f64) {
    let value = if value.is_finite() { value.clamp(0.5, 1.5) as f32 } else { 1.0 };
    SCALE.store(value.to_bits(), Ordering::Relaxed);
}

/// `LARP_EXPERIMENTAL_VIRTUAL_HUD=1`: the experimental virtual HUD, read
/// once for the run. Every reader of the switch asks here, so all agree.
pub fn virtual_hud() -> bool {
    static VIRTUAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VIRTUAL.get_or_init(|| {
        let value = std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").ok();
        virtual_hud_said(value.as_deref())
    })
}

fn virtual_hud_said(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether the experimental virtual HUD applies to `output`: the switch is
/// on and the output is wider than 16:9.
pub fn virtual_hud_enabled(output: (u32, u32)) -> bool {
    virtual_hud() && wider_than_16_9(output)
}

fn wider_than_16_9(output: (u32, u32)) -> bool {
    u64::from(output.0) * 9 > u64::from(output.1) * 16
}

pub(crate) fn active() -> bool {
    let Some(&output) = larp_core::NATIVE_OUTPUT.get() else {
        return false;
    };
    !virtual_hud_enabled(output)
        && (EDGES.load(Ordering::Relaxed) || f32::from_bits(SCALE.load(Ordering::Relaxed)) != 1.0)
}

/// Virtual dimensions used for layout. A larger virtual surface makes the
/// authored UI proportionally smaller when the title maps it to the output.
/// The centered mode uses the 16:9 authored stage, while the edge mode
/// spans the actual output aspect ratio.
pub(crate) fn virtual_size(output: (u32, u32), edges: bool, scale: f32) -> Option<(u32, u32)> {
    let (width, height) = output;
    if width == 0 || height == 0 || !scale.is_finite() || !(0.5..=1.5).contains(&scale) {
        return None;
    }
    let base_height = 2160.0_f64 / f64::from(scale);
    let base_width = if edges {
        base_height * f64::from(width) / f64::from(height)
    } else {
        base_height * 16.0 / 9.0
    };
    if base_width > 16384.0 || base_height > 16384.0 {
        return None;
    }
    Some((base_width.round() as u32, base_height.round() as u32))
}

/// Whether the screen-edge layout was selected for this run.
pub fn selected_edges() -> bool {
    EDGES.load(Ordering::Relaxed)
}

/// Read the choices fixed for this run before title initialization.
pub fn selected_virtual_size(output: (u32, u32)) -> Option<(u32, u32)> {
    virtual_size(
        output,
        EDGES.load(Ordering::Relaxed),
        f32::from_bits(SCALE.load(Ordering::Relaxed)),
    )
}

pub(crate) fn viewport_for(
    original: windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT,
    output: (u32, u32),
    minimap: bool,
    edges_enabled: bool,
    scale_setting: f32,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT> {
    let (width, height) = output;
    let (stage_width, stage_height) = virtual_size((width, height), false, 1.0)?;
    let scale = if minimap { scale_setting } else { 1.0 };
    let edges = minimap && edges_enabled;
    virtual_size((width, height), edges, scale)?;
    if u64::from(width) * 9 < u64::from(height) * 16 {
        let inv_ratio = (width as f32 * stage_height as f32) / (height as f32 * stage_width as f32);
        let top = if edges {
            2160.0 * (1.0 - inv_ratio * scale)
        } else {
            1080.0 * (1.0 - inv_ratio) + 2160.0 * inv_ratio * (1.0 - scale)
        };
        return Some(windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: top,
            Width: 3840.0 * scale,
            Height: 2160.0 * inv_ratio * scale,
            ..original
        });
    }
    let ratio = (height as f32 * stage_width as f32) / (width as f32 * stage_height as f32);
    let left = if edges { 0.0 } else { 1920.0 * (1.0 - ratio) };
    Some(windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT {
        TopLeftX: left,
        TopLeftY: 2160.0 * (1.0 - scale),
        Width: 3840.0 * ratio * scale,
        Height: 2160.0 * scale,
        ..original
    })
}

pub(crate) fn viewport(
    original: windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT,
    minimap: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT> {
    if !active() { return None; }
    let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
    viewport_for(
        original,
        (width, height),
        minimap,
        EDGES.load(Ordering::Relaxed),
        f32::from_bits(SCALE.load(Ordering::Relaxed)),
    )
}


#[cfg(test)]
mod tests {
    use super::{viewport_for, virtual_hud_said, virtual_size, wider_than_16_9};
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// cmd keeps the space in `set LARP_EXPERIMENTAL_VIRTUAL_HUD=1 && larp ...`.
    #[test]
    fn the_virtual_hud_switch_ignores_surrounding_whitespace() {
        for on in ["1", "1 ", " 1", "1
"] {
            assert!(virtual_hud_said(Some(on)), "{on:?} turns it on");
        }
        for off in ["0", "", " ", "10", "on"] {
            assert!(!virtual_hud_said(Some(off)), "{off:?} leaves it off");
        }
        assert!(!virtual_hud_said(None));
    }

    #[test]
    fn the_virtual_hud_applies_only_to_outputs_wider_than_16_9() {
        assert!(wider_than_16_9((3440, 1440)));
        assert!(wider_than_16_9((5120, 1440)));
        assert!(!wider_than_16_9((2560, 1440)));
        assert!(!wider_than_16_9((2560, 1600)));
        assert!(!wider_than_16_9((1920, 1200)));
    }

    fn base_viewport() -> D3D12_VIEWPORT {
        D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 3840.0,
            Height: 2160.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }
    }

    #[test]
    fn virtual_dimensions_preserve_layout_across_aspects_and_scales() {
        assert_eq!(virtual_size((3440, 1440), false, 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((3440, 1440), true, 1.0), Some((5160, 2160)));
        assert_eq!(virtual_size((3440, 1440), true, 0.75), Some((6880, 2880)));
        assert_eq!(virtual_size((5120, 1440), true, 1.0), Some((7680, 2160)));
        assert_eq!(virtual_size((2560, 1440), true, 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((0, 1440), true, 1.0), None);
        assert_eq!(virtual_size((3440, 1440), true, f32::NAN), None);
        assert_eq!(virtual_size((16384, 360), true, 0.5), None);
    }

    #[test]
    fn viewport_stays_within_legacy_canvas_for_16_10_and_ultrawide() {
        for output in [(2560, 1600), (1920, 1200)] {
            let centered = viewport_for(base_viewport(), output, true, false, 1.0).unwrap();
            assert_eq!(centered.TopLeftX, 0.0);
            assert!((centered.TopLeftY - 108.0).abs() < 0.01);
            assert_eq!(centered.Width, 3840.0);
            assert!((centered.Height - 1944.0).abs() < 0.01);

            let edged = viewport_for(base_viewport(), output, true, true, 0.75).unwrap();
            assert_eq!(edged.TopLeftX, 0.0);
            assert!((edged.TopLeftY - 702.0).abs() < 0.01);
            assert_eq!(edged.Width, 2880.0);
            assert!((edged.Height - 1458.0).abs() < 0.01);
        }

        let uw = viewport_for(base_viewport(), (3440, 1440), true, false, 1.0).unwrap();
        assert!(uw.TopLeftX > 0.0);
        assert!(uw.Width < 3840.0);
        assert_eq!(uw.Height, 2160.0);
    }
}
