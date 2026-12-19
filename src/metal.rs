//! The Metal (Apple GPU) backend.
//!
//! Same model and same steps as model.rs, but every step is a GPU kernel
//! from kernels.metal. The CPU's job is only to record the list of kernel
//! launches for one forward pass into a command buffer, hand it to the GPU,
//! and read back the logits.
//!
//! Apple Silicon has unified memory: the CPU and GPU share the same RAM.
//! So buffers are created "shared" and the CPU reads results directly,
//! with no copy over a bus like on a discrete GPU.
//!
//! For the correctness harness, `step` can take a tap and residual
//! overrides just like the CPU model. Then it stops after every
//! checkpoint, waits for the GPU, and reads that buffer. That is slow,
//! but it lets the same harness check the GPU layer by layer.

use std::collections::HashMap;
use std::ffi::c_void;

use metal::objc::{msg_send, sel, sel_impl};
use metal::{
    Buffer, CommandBufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};

use crate::Result;
use crate::config::Config;
use crate::generate::Engine;
use crate::model::{Model, ResidualOverrides, Tap};
use crate::weights::{Data, Format, Weight};

const KERNELS: &str = include_str!("kernels.metal");
const TOKENS_PER_PASS: u64 = 8;
/// At or above this many tokens, use the tiled matrix-unit kernel.
const TILED_MIN_TOKENS: usize = 16;
const TILE: u64 = 32;
const MV_ROWS: u64 = 4;
const MV_SIMDGROUPS: u64 = 2;
/// Simdgroups per head in the one-token attention kernel (ATTN_SPLITS in kernels.metal).
const ATTN_SPLITS: u64 = 16;
/// Most tokens the matvecn_ kernels handle in one pass (MVN_TOKENS in kernels.metal).
const MVN_TOKENS: usize = 8;
/// Fewest tokens that use the matvecn_ kernels (see matmul_at).
const MVN_MIN_TOKENS: usize = 5;
const ROWS_PER_GROUP: u64 = 4;

#[repr(C)]
struct MatDims {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
#[repr(C)]
struct NormDims {
    dim: u32,
    eps: f32,
}
#[repr(C)]
struct RopeDims {
    heads: u32,
    head_dim: u32,
    start: u32,
    row_stride: u32,
}
#[repr(C)]
struct CopyDims {
    width: u32,
    start: u32,
}
#[repr(C)]
struct AttnDims {
    q_heads: u32,
    kv_heads: u32,
    start: u32,
    kv_stride: u32,
    scale: f32,
}

struct GpuWeight {
    data: Buffer,
    scales: Option<Buffer>,
    rows: usize,
    cols: usize,
    format: Format,
}

struct GpuLayer {
    input_norm: Buffer,
    q_w: GpuWeight,
    q_b: Buffer,
    k_w: GpuWeight,
    k_b: Buffer,
    v_w: GpuWeight,
    v_b: Buffer,
    o_w: GpuWeight,
    post_norm: Buffer,
    gate_w: GpuWeight,
    up_w: GpuWeight,
    down_w: GpuWeight,
    k_cache: Buffer,
    v_cache: Buffer,
}

/// Scratch buffers for one forward pass, sized for `cap` tokens.
struct Scratch {
    cap: usize,
    tokens: Buffer,
    x: Buffer,
    hn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    ctx: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    logits: Buffer,
}

pub struct MetalEngine {
    pub cfg: Config,
    device: Device,
    queue: CommandQueue,
    pipelines: HashMap<&'static str, ComputePipelineState>,
    embed: GpuWeight,
    lm_head: Option<GpuWeight>,
    layers: Vec<GpuLayer>,
    final_norm: Buffer,
    inv_freq: Buffer,
    scratch: Option<Scratch>,
    max_ctx: usize,
    /// Tokens currently in the KV cache.
    pub len: usize,
}

fn f32_buffer(device: &Device, data: &[f32]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr() as *const c_void,
        (data.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn bytes_buffer<T>(device: &Device, data: &[T]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr() as *const c_void,
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn upload(device: &Device, w: &Weight) -> GpuWeight {
    let (data, scales) = match &w.data {
        Data::F32(v) => (bytes_buffer(device, v), None),
        Data::Bf16(v) => (bytes_buffer(device, v), None),
        Data::Q8 { q, scales } => (bytes_buffer(device, q), Some(f32_buffer(device, scales))),
        Data::Q4 { packed, scales } => (bytes_buffer(device, packed), Some(f32_buffer(device, scales))),
    };
    GpuWeight {
        data,
        scales,
        rows: w.rows,
        cols: w.cols,
        format: w.format(),
    }
}

fn read(buf: &Buffer, len: usize) -> Vec<f32> {
    // Safety: the buffer is shared memory holding at least `len` floats, and
    // the GPU has finished writing it (callers wait first).
    unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, len).to_vec() }
}

fn write(buf: &Buffer, data: &[f32]) {
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents() as *mut f32, data.len()) }
}

impl MetalEngine {
    /// Copy a loaded model to the GPU. `max_ctx` is the longest sequence
    /// the KV cache can hold.
    pub fn new(model: &Model, max_ctx: usize) -> Result<Self> {
        let cfg = model.cfg.clone();
        if cfg.head_dim() != 64 {
            return Err("the Metal attention kernel assumes head_dim 64".into());
        }
        let device = Device::system_default().ok_or("no Metal device")?;
        let options = CompileOptions::new();
        // Keep IEEE float behavior so results are comparable with the CPU.
        options.set_fast_math_enabled(false);
        let library = device.new_library_with_source(KERNELS, &options)?;
        let mut pipelines = HashMap::new();
        for name in [
            "matmul_f32",
            "matmul_bf16",
            "matmul_q8",
            "matmul_q4",
            "matvec_f32",
            "matvec_bf16",
            "matvec_q8",
            "matvec_q4",
            "matmul_tiled_f32",
            "matmul_tiled_bf16",
            "matmul_tiled_q8",
            "matmul_tiled_q4",
            "embed_f32",
            "embed_bf16",
            "rms_norm",
            "rope",
            "copy_rows",
            "attention",
            "attention_decode",
            "matvecn_bf16",
            "matvecn_q8",
            "matvecn_q4",
            "silu_mul",
            "add_in_place",
        ] {
            let f = library.get_function(name, None)?;
            pipelines.insert(name, device.new_compute_pipeline_state_with_function(&f)?);
        }

        let kv = cfg.num_key_value_heads * cfg.head_dim();
        let cache_bytes = (max_ctx * kv * 4) as u64;
        let layers = model
            .layers
            .iter()
            .map(|l| GpuLayer {
                input_norm: f32_buffer(&device, &l.input_norm),
                q_w: upload(&device, &l.q_w),
                q_b: f32_buffer(&device, &l.q_b),
                k_w: upload(&device, &l.k_w),
                k_b: f32_buffer(&device, &l.k_b),
                v_w: upload(&device, &l.v_w),
                v_b: f32_buffer(&device, &l.v_b),
                o_w: upload(&device, &l.o_w),
                post_norm: f32_buffer(&device, &l.post_norm),
                gate_w: upload(&device, &l.gate_w),
                up_w: upload(&device, &l.up_w),
                down_w: upload(&device, &l.down_w),
                k_cache: device.new_buffer(cache_bytes, MTLResourceOptions::StorageModeShared),
                v_cache: device.new_buffer(cache_bytes, MTLResourceOptions::StorageModeShared),
            })
            .collect();
        let embed = upload(&device, &model.embed);
        if !matches!(embed.format, Format::F32 | Format::Bf16) {
            return Err("embedding must be f32 or bf16".into());
        }
        Ok(MetalEngine {
            embed,
            lm_head: model.lm_head.as_ref().map(|w| upload(&device, w)),
            final_norm: f32_buffer(&device, &model.final_norm),
            inv_freq: f32_buffer(&device, &model.inv_freq),
            queue: device.new_command_queue(),
            layers,
            pipelines,
            device,
            scratch: None,
            max_ctx,
            len: 0,
            cfg,
        })
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    fn ensure_scratch(&mut self, n: usize) {
        if self.scratch.as_ref().is_some_and(|s| s.cap >= n) {
            return;
        }
        let cap = n.next_power_of_two().max(8);
        let c = &self.cfg;
        let kv = c.num_key_value_heads * c.head_dim();
        let buf = |floats: usize| {
            self.device
                .new_buffer((floats * 4) as u64, MTLResourceOptions::StorageModeShared)
        };
        self.scratch = Some(Scratch {
            cap,
            tokens: buf(cap),
            x: buf(cap * c.hidden_size),
            hn: buf(cap * c.hidden_size),
            q: buf(cap * c.hidden_size),
            k: buf(cap * kv),
            v: buf(cap * kv),
            ctx: buf(cap * c.hidden_size),
            tmp: buf(cap * c.hidden_size),
            gate: buf(cap * c.intermediate_size),
            up: buf(cap * c.intermediate_size),
            act: buf(cap * c.intermediate_size),
            logits: buf(cap * c.vocab_size),
        });
    }

    /// Run `tokens` after what is in the cache. Returns logits for every new
    /// token if `all_logits`, else for the last one. See Model::step.
    pub fn step(
        &mut self,
        tokens: &[u32],
        all_logits: bool,
        tap: Tap,
        overrides: ResidualOverrides,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        if self.len + n > self.max_ctx {
            return Err(format!("context full: {} + {n} > {}", self.len, self.max_ctx).into());
        }
        self.ensure_scratch(n);
        let debug = overrides.is_some();
        metal::objc::rc::autoreleasepool(|| self.encode_step(tokens, all_logits, tap, overrides, debug))
    }

    fn encode_step(
        &mut self,
        tokens: &[u32],
        all_logits: bool,
        tap: Tap,
        overrides: ResidualOverrides,
        debug: bool,
    ) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let n = tokens.len();
        let start = self.len;
        let (h, d) = (c.hidden_size, c.head_dim());
        let (qh, kvh) = (c.num_attention_heads, c.num_key_value_heads);
        let kv = kvh * d;
        let s = self.scratch.as_ref().unwrap();
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), s.tokens.contents() as *mut u32, n) };

        let mut rec = Recorder::new(&self.queue, &self.pipelines);
        // A checkpoint. In debug mode, wait for the GPU and hand the buffer
        // to the tap. Otherwise do nothing, so normal runs never stall.
        let mut check = |rec: &mut Recorder, name: &str, shape: [usize; 2], buf: &Buffer| {
            if debug {
                rec.sync();
                tap(name, &shape, &read(buf, shape[0] * shape[1]));
            }
        };

        rec.embed(&self.embed, &s.tokens, &s.x, n, h);
        check(&mut rec, "embed", [n, h], &s.x);

        for (i, l) in self.layers.iter().enumerate() {
            let name = |x: &str| format!("layers.{i}.{x}");
            if let Some(o) = overrides {
                rec.sync();
                write(&s.x, &o[i]);
            }
            rec.rms_norm(&s.x, &l.input_norm, &s.hn, n, h, c.rms_norm_eps);
            check(&mut rec, &name("input_norm"), [n, h], &s.hn);
            rec.matmul(&l.q_w, &s.hn, &s.q, Some(&l.q_b), n);
            rec.matmul(&l.k_w, &s.hn, &s.k, Some(&l.k_b), n);
            rec.matmul(&l.v_w, &s.hn, &s.v, Some(&l.v_b), n);
            check(&mut rec, &name("q_proj"), [n, h], &s.q);
            check(&mut rec, &name("k_proj"), [n, kv], &s.k);
            check(&mut rec, &name("v_proj"), [n, kv], &s.v);

            // Rotate q in place; rotate k straight into the cache; copy v.
            rec.rope(&s.q, &self.inv_freq, &s.q, n, qh, d, start, 0, qh * d);
            rec.rope(&s.k, &self.inv_freq, &l.k_cache, n, kvh, d, start, start, kv);
            rec.copy_rows(&s.v, &l.v_cache, n, kv, start);
            rec.attention(&s.q, &l.k_cache, &l.v_cache, &s.ctx, n, qh, kvh, start, d);
            check(&mut rec, &name("attn_context"), [n, h], &s.ctx);

            rec.matmul(&l.o_w, &s.ctx, &s.tmp, None, n);
            check(&mut rec, &name("attn"), [n, h], &s.tmp);
            rec.add(&s.x, &s.tmp, n * h);

            rec.rms_norm(&s.x, &l.post_norm, &s.hn, n, h, c.rms_norm_eps);
            check(&mut rec, &name("post_norm"), [n, h], &s.hn);
            rec.matmul(&l.gate_w, &s.hn, &s.gate, None, n);
            rec.matmul(&l.up_w, &s.hn, &s.up, None, n);
            rec.silu_mul(&s.gate, &s.up, &s.act, n * c.intermediate_size);
            rec.matmul(&l.down_w, &s.act, &s.tmp, None, n);
            check(&mut rec, &name("mlp"), [n, h], &s.tmp);
            rec.add(&s.x, &s.tmp, n * h);
            check(&mut rec, &name("out"), [n, h], &s.x);
        }

        if let Some(o) = overrides {
            rec.sync();
            write(&s.x, &o[self.layers.len()]);
        }
        rec.rms_norm(&s.x, &self.final_norm, &s.hn, n, h, c.rms_norm_eps);
        check(&mut rec, "final_norm", [n, h], &s.hn);
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let rows = if all_logits { n } else { 1 };
        let offset = if all_logits { 0 } else { ((n - 1) * h * 4) as u64 };
        rec.matmul_at(head, &s.hn, offset, &s.logits, None, rows);
        rec.finish();
        let logits = read(&s.logits, rows * c.vocab_size);
        if debug {
            tap("logits", &[rows, c.vocab_size], &logits);
        }
        self.len += n;
        Ok(logits)
    }

    /// Run a whole sequence from an empty cache and return all logits.
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.reset();
        self.step(tokens, true, &mut |_, _, _| {}, None)
    }

    /// Run a whole sequence from an empty cache, stopping at every
    /// checkpoint to hand it to `tap`. For the harness.
    pub fn forward_debug(&mut self, tokens: &[u32], tap: Tap, overrides: ResidualOverrides) -> Result<Vec<f32>> {
        self.reset();
        self.ensure_scratch(tokens.len());
        metal::objc::rc::autoreleasepool(|| self.encode_step(tokens, true, tap, overrides, true))
    }
}

impl Engine for MetalEngine {
    fn next_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.step(tokens, false, &mut |_, _, _| {}, None)
    }

    fn all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.step(tokens, true, &mut |_, _, _| {}, None)
    }

    fn cached_len(&self) -> usize {
        self.len
    }

    fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

/// Records kernel launches into a command buffer. `sync` submits what is
/// recorded, waits for the GPU, and starts a new buffer.
struct Recorder<'a> {
    queue: &'a CommandQueue,
    pipelines: &'a HashMap<&'static str, ComputePipelineState>,
    cb: &'a CommandBufferRef,
    enc: &'a ComputeCommandEncoderRef,
}

impl<'a> Recorder<'a> {
    fn new(queue: &'a CommandQueue, pipelines: &'a HashMap<&'static str, ComputePipelineState>) -> Self {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        Recorder {
            queue,
            pipelines,
            cb,
            enc,
        }
    }

    fn sync(&mut self) {
        self.enc.end_encoding();
        self.cb.commit();
        self.cb.wait_until_completed();
        self.cb = self.queue.new_command_buffer();
        self.enc = self.cb.new_compute_command_encoder();
    }

    /// Submit the last batch and wait. The recorder is used up.
    fn finish(self) {
        self.enc.end_encoding();
        self.cb.commit();
        self.cb.wait_until_completed();
        if std::env::var_os("PLUMB_GPU_TIME").is_some() {
            // GPU-side start and end of this command buffer, in seconds.
            let (start, end): (f64, f64) =
                unsafe { (msg_send![self.cb, GPUStartTime], msg_send![self.cb, GPUEndTime]) };
            eprintln!("gpu time {:.3} ms", (end - start) * 1e3);
        }
    }

    fn pipe(&self, name: &str) {
        self.enc.set_compute_pipeline_state(&self.pipelines[name]);
    }

    fn bytes<T>(&self, index: u64, value: &T) {
        self.enc.set_bytes(
            index,
            std::mem::size_of::<T>() as u64,
            value as *const T as *const c_void,
        );
    }

    fn matmul(&self, w: &GpuWeight, x: &Buffer, y: &Buffer, bias: Option<&Buffer>, n: usize) {
        self.matmul_at(w, x, 0, y, bias, n)
    }

    fn matmul_at(&self, w: &GpuWeight, x: &Buffer, x_offset: u64, y: &Buffer, bias: Option<&Buffer>, n: usize) {
        let tiled = n >= TILED_MIN_TOKENS;
        // 5..=8 tokens (longer speculative checks): matrix-vector kernels that read
        // each weight once for all tokens. For 2..=4 tokens the small-batch
        // matmul_ kernels measured faster (examples/bench_verify, min of 60 runs:
        // 4 tokens cost 1.51x a one-token step vs 2.18x), so they keep those.
        // No f32 version; f32 uses matmul_. PLUMB_NO_MATVECN turns it off (A/B runs).
        let multi = (MVN_MIN_TOKENS..=MVN_TOKENS).contains(&n)
            && w.format != Format::F32
            && std::env::var_os("PLUMB_NO_MATVECN").is_none();
        let kind = if n == 1 {
            "matvec_"
        } else if multi {
            "matvecn_"
        } else if tiled {
            "matmul_tiled_"
        } else {
            "matmul_"
        };
        let fmt = match w.format {
            Format::F32 => "f32",
            Format::Bf16 => "bf16",
            Format::Q8 => "q8",
            Format::Q4 => "q4",
        };
        self.enc
            .set_compute_pipeline_state(&self.pipelines[format!("{kind}{fmt}").as_str()]);
        self.enc.set_buffer(0, Some(&w.data), 0);
        self.enc.set_buffer(1, Some(x), x_offset);
        self.enc.set_buffer(2, Some(y), 0);
        self.enc.set_buffer(3, Some(bias.unwrap_or(y)), 0);
        self.bytes(
            4,
            &MatDims {
                m: w.rows as u32,
                k: w.cols as u32,
                n: n as u32,
                has_bias: bias.is_some() as u32,
            },
        );
        // The kernels always declare a scales buffer; bind something valid.
        self.enc.set_buffer(5, Some(w.scales.as_ref().unwrap_or(y)), 0);
        if n == 1 || multi {
            let rows_per_group = MV_ROWS * MV_SIMDGROUPS;
            let groups = MTLSize::new((w.rows as u64).div_ceil(rows_per_group), 1, 1);
            self.enc
                .dispatch_thread_groups(groups, MTLSize::new(32 * MV_SIMDGROUPS, 1, 1));
        } else if tiled {
            let groups = MTLSize::new((w.rows as u64).div_ceil(TILE), (n as u64).div_ceil(TILE), 1);
            self.enc.dispatch_thread_groups(groups, MTLSize::new(128, 1, 1));
        } else {
            let groups = MTLSize::new(
                (w.rows as u64).div_ceil(ROWS_PER_GROUP),
                (n as u64).div_ceil(TOKENS_PER_PASS),
                1,
            );
            self.enc
                .dispatch_thread_groups(groups, MTLSize::new(32 * ROWS_PER_GROUP, 1, 1));
        }
    }

    fn embed(&self, table: &GpuWeight, tokens: &Buffer, x: &Buffer, n: usize, dim: usize) {
        self.pipe(if table.format == Format::F32 {
            "embed_f32"
        } else {
            "embed_bf16"
        });
        self.enc.set_buffer(0, Some(&table.data), 0);
        self.enc.set_buffer(1, Some(tokens), 0);
        self.enc.set_buffer(2, Some(x), 0);
        self.bytes(3, &(dim as u32));
        self.enc
            .dispatch_threads(MTLSize::new(dim as u64, n as u64, 1), MTLSize::new(256, 1, 1));
    }

    fn rms_norm(&self, x: &Buffer, w: &Buffer, out: &Buffer, n: usize, dim: usize, eps: f32) {
        self.pipe("rms_norm");
        self.enc.set_buffer(0, Some(x), 0);
        self.enc.set_buffer(1, Some(w), 0);
        self.enc.set_buffer(2, Some(out), 0);
        self.bytes(3, &NormDims { dim: dim as u32, eps });
        self.enc
            .dispatch_thread_groups(MTLSize::new(n as u64, 1, 1), MTLSize::new(256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        x: &Buffer,
        inv: &Buffer,
        dst: &Buffer,
        n: usize,
        heads: usize,
        d: usize,
        start: usize,
        dst_row: usize,
        stride: usize,
    ) {
        self.pipe("rope");
        self.enc.set_buffer(0, Some(x), 0);
        self.enc.set_buffer(1, Some(inv), 0);
        self.enc.set_buffer(2, Some(dst), (dst_row * stride * 4) as u64);
        self.bytes(
            3,
            &RopeDims {
                heads: heads as u32,
                head_dim: d as u32,
                start: start as u32,
                row_stride: stride as u32,
            },
        );
        self.enc.dispatch_threads(
            MTLSize::new((d / 2) as u64, heads as u64, n as u64),
            MTLSize::new((d / 2) as u64, 1, 1),
        );
    }

    fn copy_rows(&self, src: &Buffer, dst: &Buffer, n: usize, width: usize, start: usize) {
        self.pipe("copy_rows");
        self.enc.set_buffer(0, Some(src), 0);
        self.enc.set_buffer(1, Some(dst), 0);
        self.bytes(
            2,
            &CopyDims {
                width: width as u32,
                start: start as u32,
            },
        );
        self.enc.dispatch_threads(
            MTLSize::new(width as u64, n as u64, 1),
            MTLSize::new(width.min(256) as u64, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        out: &Buffer,
        n: usize,
        qh: usize,
        kvh: usize,
        start: usize,
        d: usize,
    ) {
        // Up to MVN_TOKENS new tokens (decoding and speculative checks): split each
        // head's keys across ATTN_SPLITS simdgroups (see kernels.metal).
        let split = n <= MVN_TOKENS;
        self.pipe(if split { "attention_decode" } else { "attention" });
        self.enc.set_buffer(0, Some(q), 0);
        self.enc.set_buffer(1, Some(kc), 0);
        self.enc.set_buffer(2, Some(vc), 0);
        self.enc.set_buffer(3, Some(out), 0);
        self.bytes(
            4,
            &AttnDims {
                q_heads: qh as u32,
                kv_heads: kvh as u32,
                start: start as u32,
                kv_stride: (kvh * d) as u32,
                scale: 1.0 / (d as f32).sqrt(),
            },
        );
        if split {
            self.enc.dispatch_thread_groups(
                MTLSize::new(qh as u64, n as u64, 1),
                MTLSize::new(32 * ATTN_SPLITS, 1, 1),
            );
        } else {
            self.enc
                .dispatch_thread_groups(MTLSize::new(qh as u64, n as u64, 1), MTLSize::new(32, 1, 1));
        }
    }

    fn silu_mul(&self, gate: &Buffer, up: &Buffer, out: &Buffer, len: usize) {
        self.pipe("silu_mul");
        self.enc.set_buffer(0, Some(gate), 0);
        self.enc.set_buffer(1, Some(up), 0);
        self.enc.set_buffer(2, Some(out), 0);
        self.enc
            .dispatch_threads(MTLSize::new(len as u64, 1, 1), MTLSize::new(256, 1, 1));
    }

    fn add(&self, x: &Buffer, y: &Buffer, len: usize) {
        self.pipe("add_in_place");
        self.enc.set_buffer(0, Some(x), 0);
        self.enc.set_buffer(1, Some(y), 0);
        self.enc
            .dispatch_threads(MTLSize::new(len as u64, 1, 1), MTLSize::new(256, 1, 1));
    }
}
