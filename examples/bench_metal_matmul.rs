//! GPU time of the tiled prompt matmul for each of Qwen2.5-0.5B's matrix
//! shapes, at 512 tokens. Each kernels file given is compiled and timed, taking
//! turns, and the fastest of the runs is printed, so two versions of the
//! kernels can be compared in one process on a busy machine.
//!
//!   cargo run --release --example bench_metal_matmul [bf16|q8|q4|f32] [kernels.metal ...]
//!
//! With no files it times src/kernels.metal. TILES and THREADS (comma
//! lists, one per file, default 32 and 128) set each version's tile size and
//! threads per threadgroup, for trying other shapes.

use std::ffi::c_void;

use metal::objc::{msg_send, sel, sel_impl};
use metal::{CompileOptions, Device, MTLResourceOptions, MTLSize};

#[repr(C)]
struct MatDims {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let fmt = args.first().map_or("bf16", String::as_str).to_string();
    let files: Vec<String> = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        vec![concat!(env!("CARGO_MANIFEST_DIR"), "/src/kernels.metal").into()]
    };
    let tile: Vec<u64> = std::env::var("TILES")
        .map(|t| t.split(',').map(|v| v.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![32; files.len()]);
    let threads: Vec<u64> = std::env::var("THREADS")
        .map(|t| t.split(',').map(|v| v.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![128; files.len()]);
    let device = Device::system_default().expect("no Metal device");
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let pipes: Vec<_> = files
        .iter()
        .map(|f| {
            let lib = device
                .new_library_with_source(&std::fs::read_to_string(f).unwrap(), &opts)
                .unwrap();
            let func = lib.get_function(&format!("matmul_tiled_{fmt}"), None).unwrap();
            device.new_compute_pipeline_state_with_function(&func).unwrap()
        })
        .collect();
    let queue = device.new_command_queue();
    let n = 512u64;
    let buf = |bytes: u64| device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
    for (name, m, k) in [
        ("gate/up 4864x896", 4864u64, 896u64),
        ("down 896x4864", 896, 4864),
        ("q/o 896x896", 896, 896),
        ("k/v 128x896", 128, 896),
    ] {
        let wbytes = match fmt.as_str() {
            "f32" => m * k * 4,
            "bf16" => m * k * 2,
            "q8" => m * k,
            _ => m * k / 2,
        };
        let w = buf(wbytes);
        // Small values so nothing overflows: fill the raw bytes with 0x3c.
        unsafe { std::ptr::write_bytes(w.contents() as *mut u8, 0x3c, wbytes as usize) };
        let scales = buf(m * k / 32 * 4 + 4);
        let x = buf(n * k * 4);
        let y = buf(n * m * 4);
        for b in [&scales, &x] {
            let f = unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut f32, b.length() as usize / 4) };
            for (i, v) in f.iter_mut().enumerate() {
                *v = ((i % 97) as f32 - 48.0) * 1e-3;
            }
        }
        let mut best = vec![f64::MAX; pipes.len()];
        for _ in 0..30 {
            for (i, p) in pipes.iter().enumerate() {
                let cb = queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(p);
                enc.set_buffer(0, Some(&w), 0);
                enc.set_buffer(1, Some(&x), 0);
                enc.set_buffer(2, Some(&y), 0);
                enc.set_buffer(3, Some(&y), 0);
                let d = MatDims {
                    m: m as u32,
                    k: k as u32,
                    n: n as u32,
                    has_bias: 0,
                };
                enc.set_bytes(
                    4,
                    std::mem::size_of::<MatDims>() as u64,
                    &d as *const _ as *const c_void,
                );
                enc.set_buffer(5, Some(&scales), 0);
                let t = tile[i];
                enc.dispatch_thread_groups(
                    MTLSize::new(m.div_ceil(t), n.div_ceil(t), 1),
                    MTLSize::new(threads[i], 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let (s, e): (f64, f64) = unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
                best[i] = best[i].min((e - s) * 1e3);
            }
        }
        let flops = 2.0 * (n * m * k) as f64;
        let cols: Vec<String> = best
            .iter()
            .map(|ms| format!("{ms:8.3} ms {:5.2} TFLOP/s", flops / ms / 1e9))
            .collect();
        println!("{name:<18} {}", cols.join("  |  "));
    }
}
