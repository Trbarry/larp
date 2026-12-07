//! Forced anisotropic filtering (`anisotropic_filtering` in the settings
//! file, `LARP_ANISOTROPY`): the title's trilinear samplers become
//! anisotropic ones of the level asked for, and its own anisotropic ones
//! get that level where theirs is lower. Roads and floors seen at a grazing
//! angle then keep their detail instead of smearing into the coarser mip.
//!
//! Only samplers that filter like a material's are changed: minification,
//! magnification and mip filters all linear (`MIN_MAG_MIP_LINEAR`) or
//! already anisotropic, a plain reduction (no comparison: shadow maps keep
//! theirs; no minimum or maximum), no border address mode (lookup tables
//! and shadow atlases sample with one) and more than one mip level reachable
//! (a greatest LOD above the least). Point filtering, bilinear with a point
//! mip (`MIN_MAG_LINEAR_MIP_POINT`: anisotropy on D3D12 makes the mip
//! linear too, which such a sampler did not ask for) and every other mix
//! are left as the title made them. Whether the view behind a sampler is a
//! mipmapped 2D texture is not known where a sampler is made: a sampler
//! that meets these rules on a texture of one level, or in a pass whose
//! footprint is isotropic (screen-space passes), samples as before but for
//! the hardware's anisotropic path.
//!
//! The three places a title sampler becomes a host one: the title's D3D12
//! sampler descriptions written to its heaps (`CreateSampler`), its console
//! descriptions (`CreateSamplerX`, `crate::sampler`), and the static
//! samplers of its shaders (`crate::pipeline`, made in a fixed order with
//! their upgraded forms after the title's: `crate::pipeline::samplers`).
//!
//! Fixed at the start: samplers and pipelines are made as the title makes
//! them, so a change mid-run would mix both. Off unless asked: a choice of
//! picture over a little card bandwidth, which the launcher makes.

use std::sync::Once;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D12::*;

/// The level asked for: 0 off, else 2, 4, 8 or 16.
static ASKED: AtomicU32 = AtomicU32::new(0);
static LOGGED: Once = Once::new();
/// Samplers given the level and samplers looked at but left, since start
/// (heap and console descriptions and static samplers as pipelines are
/// made: one sampler made twice counts twice).
static UPGRADED: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);

const LINEAR: u32 = 0x15; // D3D12_FILTER_MIN_MAG_MIP_LINEAR
const ANISOTROPIC: u32 = 0x55; // D3D12_FILTER_ANISOTROPIC
const BORDER: u32 = 4; // D3D12_TEXTURE_ADDRESS_MODE_BORDER

/// A level as the host takes it: 0 (off) below 2, else the greatest power
/// of two not above it, at most 16.
pub(crate) fn level_of(asked: u32) -> u32 {
    match asked {
        0 | 1 => 0,
        n => 1 << n.min(16).ilog2(),
    }
}

/// The settings' value (`None`: the default, off). Called before the
/// title starts; later calls change samplers made after them only.
pub fn ask(level: Option<u32>) {
    ASKED.store(level_of(level.unwrap_or(0)), Relaxed);
}

/// The level samplers are made with: 0 off.
pub(crate) fn level() -> u32 {
    let level = ASKED.load(Relaxed);
    LOGGED.call_once(|| {
        tracing::info!(
            on = level > 0,
            level,
            "perf: forced anisotropic filtering of trilinear and anisotropic samplers (LARP_ANISOTROPY / anisotropic_filtering)"
        );
    });
    level
}

/// The menu's line.
pub fn status() -> String {
    let level = ASKED.load(Relaxed);
    let (up, kept) = (UPGRADED.load(Relaxed), KEPT.load(Relaxed));
    if level == 0 {
        "off (the title's filtering)".to_owned()
    } else if up + kept == 0 {
        format!("{level}x, from the next start (no sampler made yet)")
    } else {
        format!("{level}x: {up} samplers upgraded, {kept} left as the title made them")
    }
}

/// What a sampler becomes at `level`: its filter and anisotropy, if it is
/// one to change. The rules of the module's text.
fn upgrade(level: u32, filter: u32, address: [u32; 3], anisotropy: u32, min_lod: f32, max_lod: f32) -> Option<(u32, u32)> {
    if level == 0 {
        return None;
    }
    let had = match filter {
        LINEAR => 1,
        ANISOTROPIC => anisotropy.clamp(1, 16),
        _ => return None,
    };
    if address.contains(&BORDER) || max_lod.is_nan() || max_lod <= 0.0 || max_lod <= min_lod || had >= level {
        return None;
    }
    Some((ANISOTROPIC, level))
}

fn count(changed: bool) {
    if changed {
        UPGRADED.fetch_add(1, Relaxed);
    } else {
        KEPT.fetch_add(1, Relaxed);
    }
}

/// A host sampler description (the title's heap samplers, its console
/// ones) at the level asked for.
pub(crate) fn heap(desc: &mut D3D12_SAMPLER_DESC) {
    let level = level();
    if level == 0 {
        return;
    }
    let address = [desc.AddressU.0 as u32, desc.AddressV.0 as u32, desc.AddressW.0 as u32];
    let up = upgrade(level, desc.Filter.0 as u32, address, desc.MaxAnisotropy, desc.MinLOD, desc.MaxLOD);
    if let Some((filter, anisotropy)) = up {
        desc.Filter = D3D12_FILTER(filter as i32);
        desc.MaxAnisotropy = anisotropy;
    }
    count(up.is_some());
}

/// A static sampler at `level` (no counting, no log: also what the fixed
/// list of static samplers is made from).
pub(crate) fn static_at(level: u32, s: &StaticSampler) -> StaticSampler {
    match upgrade(level, s.filter, s.address, s.max_anisotropy, s.min_lod, s.max_lod) {
        Some((filter, max_anisotropy)) => StaticSampler { filter, max_anisotropy, ..*s },
        None => *s,
    }
}

/// A shader's static samplers at the level asked for.
pub(crate) fn statics(samplers: &[StaticSampler]) -> std::borrow::Cow<'_, [StaticSampler]> {
    let level = level();
    if level == 0 || samplers.is_empty() {
        return std::borrow::Cow::Borrowed(samplers);
    }
    std::borrow::Cow::Owned(
        samplers
            .iter()
            .map(|s| {
                let up = static_at(level, s);
                count(up != *s);
                up
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(filter: u32, address: [u32; 3], anisotropy: u32, max_lod: f32) -> StaticSampler {
        StaticSampler {
            filter,
            address,
            mip_lod_bias: 0.0,
            max_anisotropy: anisotropy,
            comparison: 1,
            border: 0,
            min_lod: 0.0,
            max_lod,
        }
    }

    #[test]
    fn levels_are_powers_of_two_up_to_sixteen() {
        let got: Vec<u32> = [0, 1, 2, 3, 4, 7, 8, 15, 16, 64].into_iter().map(level_of).collect();
        assert_eq!(got, [0, 0, 2, 2, 4, 4, 8, 8, 16, 16]);
    }

    #[test]
    fn trilinear_wrap_samplers_become_anisotropic() {
        let s = sampler(LINEAR, [1, 1, 1], 1, 12.0);
        let up = static_at(16, &s);
        assert_eq!((up.filter, up.max_anisotropy), (ANISOTROPIC, 16));
        assert_eq!(static_at(0, &s), s, "off changes nothing");
        // Clamped ones too (a material at an atlas edge).
        assert_eq!(static_at(8, &sampler(LINEAR, [3, 3, 3], 1, 12.0)).filter, ANISOTROPIC);
    }

    #[test]
    fn the_titles_higher_anisotropy_stays_and_a_lower_one_rises() {
        let s = sampler(ANISOTROPIC, [1, 1, 1], 8, 12.0);
        assert_eq!(static_at(4, &s), s);
        assert_eq!(static_at(8, &s), s);
        assert_eq!(static_at(16, &s).max_anisotropy, 16);
    }

    #[test]
    fn point_bilinear_comparison_reduction_border_and_one_level_samplers_stay() {
        for s in [
            sampler(0x00, [1, 1, 1], 1, 12.0), // point
            sampler(0x14, [1, 1, 1], 1, 12.0), // bilinear, point mip
            sampler(0x95, [3, 3, 3], 1, 12.0), // comparison (shadows)
            sampler(0xD5, [3, 3, 3], 4, 12.0), // anisotropic comparison
            sampler(0x115, [3, 3, 3], 1, 12.0), // minimum
            sampler(0x195, [3, 3, 3], 1, 12.0), // maximum
            sampler(LINEAR, [4, 4, 3], 1, 12.0), // border
            sampler(ANISOTROPIC, [1, 4, 1], 4, 12.0), // border
            sampler(LINEAR, [1, 1, 1], 1, 0.0), // mip 0 only
        ] {
            assert_eq!(static_at(16, &s), s, "{s:?}");
        }
    }

    #[test]
    fn heap_descriptions_follow_the_same_rules() {
        let mut d = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            MaxAnisotropy: 1,
            MaxLOD: f32::MAX,
            ..Default::default()
        };
        let address = [1, 1, 1];
        assert_eq!(upgrade(8, d.Filter.0 as u32, address, d.MaxAnisotropy, d.MinLOD, d.MaxLOD), Some((ANISOTROPIC, 8)));
        d.MinLOD = 3.0;
        d.MaxLOD = 3.0;
        assert_eq!(upgrade(8, d.Filter.0 as u32, address, d.MaxAnisotropy, d.MinLOD, d.MaxLOD), None);
    }
}
