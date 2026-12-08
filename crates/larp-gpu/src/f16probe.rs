//! The probe of the host's f32-to-f16 conversion, run once when the device
//! is made: where the device runs native 16-bit operations and its
//! `fptrunc float to half` rounds as the console's `v_cvt_f16_f32` does (to
//! nearest even, f16 denormals kept; toward zero with the correction the
//! translation adds), f32 results narrowed to f16 take it
//! (`larp_shader::emit::set_host_native_f16`, about 12 operations where the
//! conversion on the bits takes 41). Any failure (no native 16-bit
//! operations, a pipeline or dispatch error, one result off) leaves the
//! conversion on the bits. `LARP_NATIVE_F16=0` skips the probe.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// Runs the probe on `device` and tells the translator what it found.
pub(crate) fn run(device: &ID3D12Device) {
    if matches!(std::env::var("LARP_NATIVE_F16").ok().as_deref().map(str::trim), Some("0")) {
        return;
    }
    let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    // SAFETY: a feature query into a struct of its size.
    let native = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), size_of_val(&o4) as u32)
    }
    .is_ok()
        && o4.Native16BitShaderOpsSupported.as_bool();
    if !native {
        tracing::info!("host device: no native 16-bit shader operations; f16 narrowing stays on the bits");
        return;
    }
    let start = std::time::Instant::now();
    match probe(device) {
        Ok(()) => {
            larp_shader::emit::set_host_native_f16(true);
            tracing::info!(ms = start.elapsed().as_millis() as u64, "host device: f16 conversion matches the console's; narrowing takes it");
        }
        Err(why) => tracing::info!(%why, "host device: f16 conversion probe failed; narrowing stays on the bits"),
    }
}

fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
        .map_err(|e| e.to_string())?;
    r.ok_or_else(|| "no buffer".to_owned())
}

fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

fn probe(device: &ID3D12Device) -> Result<(), String> {
    let mut xs = larp_shader::emit::f16_probe_inputs();
    xs.resize(xs.len().next_multiple_of(64), 0);
    let n = xs.len();
    let dxil = larp_shader::emit::f16_probe_shader(n as u32);
    let bytes = 8 * n as u64;
    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: u32::from(larp_shader::emit::F16_PROBE_UAV),
                RegisterSpace: larp_shader::emit::ROOT_CBV_SPACE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root = crate::host::root_signature_from_params(device, &[param]).map_err(|e| e.to_string())?;
    // SAFETY: D3D12 calls on live objects with valid descriptions; every
    // resource outlives the list's execution, which is waited for below.
    unsafe {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&desc).map_err(|e| e.to_string())?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .map_err(|e| e.to_string())?;
        let alloc: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, &pso)
            .map_err(|e| e.to_string())?;
        let up = buffer(device, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let work = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)?;
        let back = buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        std::ptr::write_bytes(p.cast::<u8>(), 0, bytes as usize);
        std::ptr::copy_nonoverlapping(xs.as_ptr(), p.cast::<u32>(), n);
        up.Unmap(0, None);
        // (a buffer in the common state promotes to a copy destination)
        list.CopyBufferRegion(&work, 0, &up, 0, bytes);
        list.ResourceBarrier(&[transition(&work, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetComputeRootSignature(&root);
        list.SetComputeRootUnorderedAccessView(0, work.GetGPUVirtualAddress());
        list.Dispatch((n / 64) as u32, 1, 1);
        list.ResourceBarrier(&[transition(&work, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&back, 0, &work, 0, bytes);
        list.Close().map_err(|e| e.to_string())?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
        queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
        let start = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            if let Err(e) = device.GetDeviceRemovedReason() {
                return Err(format!("device removed: {e}"));
            }
            if start.elapsed().as_secs() > 10 {
                return Err("the probe did not complete".to_owned());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        let out = std::slice::from_raw_parts(p.cast::<u32>().add(n), n).to_vec();
        back.Unmap(0, None);
        for (&x, &got) in xs.iter().zip(&out) {
            for (rtz, got) in [(false, got & 0xFFFF), (true, got >> 16)] {
                let want = larp_shader::emit::f16_reference(x, rtz);
                if got != want {
                    return Err(format!("{x:#010x} (toward zero: {rtz}) gave {got:#06x}, want {want:#06x}"));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;

    /// The probe on the default adapter: it runs, and on the RTX 5070 Laptop
    /// (whose conversion rounds as the console's) it passes. Reported, not
    /// asserted, where the adapter has no native 16-bit operations.
    #[test]
    fn f16_probe_runs_on_the_default_adapter() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: device creation into a valid out pointer.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device; skipped");
            return;
        }
        let device = device.expect("a device");
        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        // SAFETY: a feature query into a struct of its size.
        let native = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), size_of_val(&o4) as u32)
        }
        .is_ok()
            && o4.Native16BitShaderOpsSupported.as_bool();
        if !native {
            eprintln!("no native 16-bit operations; skipped");
            return;
        }
        let started = std::time::Instant::now();
        let r = super::probe(&device);
        eprintln!("f16 probe: {r:?} in {:?}", started.elapsed());
        assert!(r.is_ok(), "{r:?}");
    }
}
