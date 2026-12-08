//! Probe: what D3D12 graphics pipelines take of the card's own memory on
//! this driver - at creation, at their first draw, and after release.
//!
//! Build and run (outside the workspace; any target directory):
//! `cargo run --release --offline -- [pipelines=1500] [statements=120] [seed=0]`.
//! Each pipeline has its own pixel shader (some 20 KB of DXBC at 120
//! statements); the card's memory in use is read from
//! `IDXGIAdapter3::QueryVideoMemoryInfo` 1.5 s after each step.
//!
//! RTX 5070 Laptop, driver 621.40, 1,000 pipelines (2026-12-08): made,
//! +0.0 MB; drawn once, +39.9 MB (about 40 KB each); drawn again, +0.0;
//! released, +0.0; 1,000 new pipelines made and drawn after that, +0.0
//! (the room freed was reused); made again from the driver's cache in
//! 0.12 ms each (19.5 ms each the first time, 8 threads).
use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::Fxc::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::*;
use windows::core::*;

struct Shared<T>(T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

fn mem(adapter: &IDXGIAdapter3) -> (u64, u64) {
    let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    unsafe {
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own).unwrap();
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared).unwrap();
    }
    (own.CurrentUsage, shared.CurrentUsage)
}

fn compile(src: &str, target: PCSTR) -> Vec<u8> {
    let mut code = None;
    let mut err = None;
    let r = unsafe {
        D3DCompile(
            src.as_ptr() as *const c_void,
            src.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            target,
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut err),
        )
    };
    if r.is_err() {
        let e: ID3DBlob = err.unwrap();
        let msg = unsafe { std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize()) };
        panic!("compile: {}", String::from_utf8_lossy(msg));
    }
    let code: ID3DBlob = code.unwrap();
    unsafe { std::slice::from_raw_parts(code.GetBufferPointer() as *const u8, code.GetBufferSize()).to_vec() }
}

fn pixel_source(i: usize, statements: usize) -> String {
    let mut s = String::from("float4 main(float4 p : SV_Position) : SV_Target {\n float4 a = p * 0.0013;\n float4 b = p.yzwx * 0.0007;\n");
    for j in 0..statements {
        let k = (i * 7919 + j * 104729) % 100003;
        let c1 = 1.0 + (k % 997) as f32 / 1000.0;
        let c2 = (k % 389) as f32 / 97.0;
        match j % 4 {
            0 => s += &format!(" a = sin(a * {c1:.5} + {c2:.5}) * cos(b.yzwx * {c2:.4} + {c1:.4});\n"),
            1 => s += &format!(" b = frac(b * {c1:.5} + a.wzyx * {c2:.5}) + sqrt(abs(a) + {c1:.3});\n"),
            2 => s += &format!(" a = (a > b.zwxy) ? a * {c2:.5} - b : lerp(a, b, {c1:.4} * 0.5);\n"),
            _ => s += &format!(" b = exp2(-abs(a * {c2:.4})) * rsqrt(b * b + {c1:.4});\n"),
        }
    }
    s += " return a + b;\n}\n";
    s
}

const VS: &str = "float4 main(uint id : SV_VertexID) : SV_Position { float2 uv = float2((id << 1) & 2, id & 2); return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); }";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1500);
    let statements: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(120);
    let seed: usize = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(0);
    unsafe { run(n, statements, seed) }
}

unsafe fn run(n: usize, statements: usize, seed: usize) {
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).unwrap();
        let desc = adapter.GetDesc1().unwrap();
        let name = String::from_utf16_lossy(&desc.Description[..desc.Description.iter().position(|&c| c == 0).unwrap()]);
        println!("adapter {name}");
        let mb = |b: u64| b as f64 / 1048576.0;
        let base = mem(&adapter);
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let mut fence_value = 0u64;
        let mut wait_idle = || {
            fence_value += 1;
            queue.Signal(&fence, fence_value).unwrap();
            fence.SetEventOnCompletion(fence_value, event).unwrap();
            WaitForSingleObject(event, INFINITE);
        };
        // Root signature: empty.
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC::default();
        let mut blob = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let blob: ID3DBlob = blob.unwrap();
        let root: ID3D12RootSignature = device
            .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()))
            .unwrap();
        // Target.
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut rt: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut rt)
            .unwrap();
        let rt = rt.unwrap();
        let rtv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&rt, None, rtv);
        std::thread::sleep(Duration::from_millis(1500));
        let start = mem(&adapter);
        println!("device made: card {:.1} MB (before the device {:.1}), shared {:.1} MB", mb(start.0), mb(base.0), mb(start.1));

        let vs = compile(VS, s!("vs_5_1"));
        let shaders = |set: usize| -> Vec<Vec<u8>> {
            let t = Instant::now();
            let out: Vec<Vec<u8>> = std::thread::scope(|sc| {
                let chunks: Vec<_> = (0..8)
                    .map(|w| {
                        sc.spawn(move || {
                            (0..n).filter(|i| i % 8 == w).map(|i| (i, compile(&pixel_source(set * 1_000_000 + seed * 100_000 + i, statements), s!("ps_5_1")))).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                let mut all: Vec<(usize, Vec<u8>)> = chunks.into_iter().flat_map(|h| h.join().unwrap()).collect();
                all.sort_by_key(|(i, _)| *i);
                all.into_iter().map(|(_, c)| c).collect()
            });
            let bytes: usize = out.iter().map(Vec::len).sum();
            println!("  compiled {n} pixel shaders, {} KB of DXBC ({} bytes each on average) in {:.1} s", bytes / 1024, bytes / n, t.elapsed().as_secs_f32());
            out
        };
        let make = |ps: &[Vec<u8>]| -> Vec<ID3D12PipelineState> {
            let t = Instant::now();
            let dev = Shared(device.clone());
            let root = Shared(root.clone());
            let vs = &vs;
            let out: Vec<ID3D12PipelineState> = std::thread::scope(|sc| {
                let dev = &dev;
                let root = &root;
                let handles: Vec<_> = (0..8)
                    .map(|w| {
                        sc.spawn(move || {
                            let mut made = Vec::new();
                            for (i, p) in ps.iter().enumerate().filter(|(i, _)| i % 8 == w) {
                                let mut blend = D3D12_BLEND_DESC::default();
                                blend.RenderTarget[0].RenderTargetWriteMask = 0xF;
                                blend.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
                                blend.RenderTarget[0].DestBlend = D3D12_BLEND_ZERO;
                                blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
                                blend.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
                                blend.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
                                blend.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
                                blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NOOP;
                                let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                                    pRootSignature: std::mem::transmute_copy(&root.0),
                                    VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
                                    PS: D3D12_SHADER_BYTECODE { pShaderBytecode: p.as_ptr() as _, BytecodeLength: p.len() },
                                    BlendState: blend,
                                    SampleMask: u32::MAX,
                                    RasterizerState: D3D12_RASTERIZER_DESC {
                                        FillMode: D3D12_FILL_MODE_SOLID,
                                        CullMode: D3D12_CULL_MODE_NONE,
                                        DepthClipEnable: true.into(),
                                        ..Default::default()
                                    },
                                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                                    NumRenderTargets: 1,
                                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                    ..Default::default()
                                };
                                desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
                                let pso: ID3D12PipelineState = dev.0.CreateGraphicsPipelineState(&desc).unwrap();
                                made.push((i, Shared(pso)));
                            }
                            made
                        })
                    })
                    .collect();
                let mut all: Vec<_> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
                all.sort_by_key(|(i, _)| *i);
                all.into_iter().map(|(_, p)| p.0).collect()
            });
            println!("  made {} pipelines in {:.2} s ({:.2} ms each, 8 threads)", out.len(), t.elapsed().as_secs_f32(), t.elapsed().as_secs_f64() * 1000.0 / out.len() as f64);
            out
        };
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.Close().unwrap();
        let mut draw = |psos: &[ID3D12PipelineState]| {
            let t = Instant::now();
            for chunk in psos.chunks(256) {
                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                list.SetGraphicsRootSignature(&root);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.RSSetViewports(&[D3D12_VIEWPORT { Width: 64.0, Height: 64.0, MaxDepth: 1.0, ..Default::default() }]);
                list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: 64, bottom: 64 }]);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                for p in chunk {
                    list.SetPipelineState(p);
                    list.DrawInstanced(3, 1, 0, 0);
                }
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                wait_idle();
            }
            println!("  drew once with each of {} pipelines in {:.2} s", psos.len(), t.elapsed().as_secs_f32());
        };
        let say = |what: &str, last: &mut (u64, u64)| {
            std::thread::sleep(Duration::from_millis(1500));
            let now = mem(&adapter);
            println!(
                "{what}: card {:.1} MB ({:+.1} since the last figure, {:+.1} since the device), shared {:.1} MB ({:+.1})",
                mb(now.0),
                mb(now.0) - mb(last.0),
                mb(now.0) - mb(start.0),
                mb(now.1),
                mb(now.1) - mb(last.1)
            );
            *last = now;
        };
        let mut last = start;
        let ps_a = shaders(1);
        let a = make(&ps_a);
        say("set A made, never drawn", &mut last);
        draw(&a[..n / 2]);
        say("half of set A drawn once", &mut last);
        draw(&a[n / 2..]);
        say("all of set A drawn once", &mut last);
        draw(&a);
        say("set A drawn again", &mut last);
        drop(a);
        say("set A released", &mut last);
        let ps_b = shaders(2);
        let b = make(&ps_b);
        say("set B (new shaders) made", &mut last);
        draw(&b);
        say("set B drawn once", &mut last);
        drop(b);
        say("set B released", &mut last);
        let a2 = make(&ps_a);
        say("set A made again (driver cache warm)", &mut last);
        draw(&a2);
        say("set A drawn again after its re-creation", &mut last);
        drop(a2);
        say("set A released again", &mut last);
        let _ = CloseHandle(event);
    }
}
