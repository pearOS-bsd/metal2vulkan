// SPDX-License-Identifier: GPL-2.0-or-later
//! pear-metal-helper: the Metal API of metal2vulkan-runtime behind a stream socket, for PearMetalDriver.
//!
//! The protocol is `driver/pmw.h` of github.com/pearOS-bsd/Metal (BSD-2-Clause), documented in its
//! `docs/HELPER-PROTOCOL.md`: requests answered in order, a command buffer's commands sent whole at
//! commit, buffers in POSIX shared memory that the driver makes and this process adopts.
//!
//! ```sh
//! pear-metal-helper [SOCKET]      # default /var/run/pear-metal.sock
//! ```

use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::metal;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::bind::ArgumentDescriptor;
use metal2vulkan::metal::TextureSwizzleChannels;
use metal2vulkan::pipeline::{ColorAttachmentDescriptor, ComputePipelineDescriptor, RenderPipelineDescriptor, StageSource, VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor};
use metal2vulkan_runtime::{
    BlitOption, Buffer, ClearColor, CommandBuffer, CommandBufferStatus, CommandQueue, ComputePipelineState, Device, Function,
    ArgumentEncoder, DepthStencilState, HostMemory, ResourceRef, IoSurfacePlane, Library, LoadAction, Origin, PipelineOptions, Region, RenderPassDescriptor, RenderPipelineState, ResourceOptions,
    SamplerState, ScissorRect, Size, StoreAction, Texture, TextureDescriptor, Viewport, VisibilityResultMode, VisibilityResultType,
    FunctionHandle, VisibleFunctionTable, VisibleFunctionTableDescriptor,
};
use std::collections::HashMap;
use std::ffi::CString;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const VERSION: u32 = 1;
const HELLO: u32 = 1;
const RELEASE: u32 = 2;
const LIMITS: u32 = 3;
const BUFFER_NEW: u32 = 10;
const LIBRARY_NEW: u32 = 20;
const LIBRARY_FILE: u32 = 22;
const FUNCTION_NEW: u32 = 21;
const LIBRARY_SOURCE: u32 = 23;
const DYNLIB_NEW: u32 = 24;
const DYNLIB_FILE: u32 = 25;
const DYNLIB_SERIALIZE: u32 = 26;
const TEXTURE_NEW: u32 = 11;
const TEXTURE_VIEW: u32 = 15;
const BUFFER_TEXTURE: u32 = 16;
const TEXTURE_REPLACE: u32 = 12;
const TEXTURE_GET: u32 = 13;
const TEXTURE_IOSURFACE: u32 = 14;
const COMPUTE_PSO_NEW: u32 = 30;
const FUNCTION_HANDLE: u32 = 37;
const VFT_NEW: u32 = 38;
const VFT_SET: u32 = 39;
const RENDER_PSO_NEW: u32 = 31;
const SAMPLER_NEW: u32 = 32;
const DEPTH_STENCIL_NEW: u32 = 33;
const TEXTURE_VIEW_FULL: u32 = 17;
const ARGENC_NEW: u32 = 34;
const ARGENC_ARGS: u32 = 35;
const ARGENC_SET: u32 = 36;
const COMMIT: u32 = 40;
const WAIT: u32 = 41;

const C_COMPUTE_BEGIN: u16 = 1;
const C_SET_VFT: u16 = 54;
const C_SET_VISIBILITY: u16 = 53;
const C_RENDER_BEGIN: u16 = 2;
const C_SET_TEXTURE: u16 = 13;
const C_SET_SAMPLER: u16 = 14;
const C_SET_RENDER_PSO: u16 = 30;
const C_SET_VIEWPORT: u16 = 31;
const C_SET_SCISSOR: u16 = 32;
const C_DRAW: u16 = 33;
const C_DRAW_INDEXED: u16 = 34;
const C_SET_CULL: u16 = 35;
const C_SET_DEPTH_STENCIL: u16 = 36;
const C_SET_STENCIL_REF: u16 = 37;
const C_SET_BLEND_COLOR: u16 = 38;
const C_SET_FILL_MODE: u16 = 39;
const C_COPY_TEX_TEX: u16 = 44;
const C_SET_DEPTH_BIAS: u16 = 45;
const C_SET_DEPTH_CLIP: u16 = 46;
const C_COPY_TEXTURE: u16 = 47;
const C_GEN_MIPMAPS: u16 = 48;
const C_DISPATCH_INDIRECT: u16 = 22;
const C_DRAW_INDIRECT: u16 = 49;
const C_DRAW_INDEXED_INDIRECT: u16 = 50;
const C_SET_LINE_WIDTH: u16 = 51;
const C_USE_RESOURCE: u16 = 52;
const C_COPY_BUF_TEX: u16 = 42;
const C_COPY_TEX_BUF: u16 = 43;
const C_BLIT_BEGIN: u16 = 3;
const C_END: u16 = 4;
const C_SET_COMPUTE_PSO: u16 = 10;
const C_SET_BUFFER: u16 = 11;
const C_SET_BYTES: u16 = 12;
const C_SET_TG_MEMORY: u16 = 15;
const C_DISPATCH_THREADS: u16 = 20;
const C_DISPATCH_TGROUPS: u16 = 21;
const C_COPY_BUF: u16 = 40;
const C_FILL_BUF: u16 = 41;

type Res<T> = Result<T, String>;

fn device() -> Res<&'static Device> {
    static DEVICE: OnceLock<Result<Device, String>> = OnceLock::new();
    DEVICE
        .get_or_init(|| Device::system_default().map_err(|e| format!("no Vulkan device: {e:?}")))
        .as_ref()
        .map_err(|e| e.clone())
}

/// A POSIX shared memory object of the driver, mapped here for the life of the buffer that adopts it.
struct Mapping {
    ptr: *mut libc::c_void,
    len: usize,
}
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: ptr/len are the result of the mmap below, unmapped once.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}
unsafe impl Send for Mapping {}

fn map_shm(name: &str, len: usize) -> Res<Mapping> {
    let cname = CString::new(name).map_err(|_| "a shm name with a NUL".to_string())?;
    // SAFETY: plain libc calls on our own arguments; the fd is closed after the mapping.
    unsafe {
        let fd = libc::shm_open(cname.as_ptr(), libc::O_RDWR, 0);
        if fd < 0 {
            return Err(format!("shm_open {name}: {}", io::Error::last_os_error()));
        }
        let ptr = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        libc::close(fd);
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap {name}: {}", io::Error::last_os_error()));
        }
        Ok(Mapping { ptr, len })
    }
}

/// the memory of an IOSurface through darwinator's /dev/iosurface (its src/iosurface_dev.h: struct iosurf_open, IOSURF_IOC_OPEN):
/// the mapping and the layout the kernel keeps for the surface
#[repr(C)]
#[derive(Default)]
struct IosurfOpen { id: u32, fd: i32, width: u32, height: u32, bytes_per_row: u32, pixel_format: u32, bytes_per_element: u32, pad: u32, alloc_size: u64 }
const IOSURF_IOC_OPEN: libc::c_ulong = 0xc028_5301;

fn map_iosurface(id: u32) -> Res<(Mapping, IosurfOpen)> {
    let mut io = IosurfOpen { id, ..Default::default() };
    // SAFETY: plain libc calls on our own arguments; the descriptors are closed after the mapping.
    unsafe {
        let d = libc::open(c"/dev/iosurface".as_ptr(), libc::O_RDWR);
        if d < 0 { return Err(format!("/dev/iosurface: {}", io::Error::last_os_error())); }
        let rc = libc::ioctl(d, IOSURF_IOC_OPEN, &mut io as *mut IosurfOpen);
        let err = io::Error::last_os_error();
        libc::close(d);
        if rc != 0 { return Err(format!("IOSurface {id}: {err}")); }
        let len = (io.alloc_size as usize + 4095) & !4095;
        let ptr = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, io.fd, 0);
        libc::close(io.fd);
        if ptr == libc::MAP_FAILED { return Err(format!("mmap IOSurface {id}: {}", io::Error::last_os_error())); }
        Ok((Mapping { ptr, len }, io))
    }
}

/// a pmw_texture_desc of the wire as the runtime's descriptor
fn texture_desc(r: &mut Rd) -> Res<TextureDescriptor> {
    let ty = r.u32()?; let fmt = r.u32()?; let usage = r.u32()?; let _storage = r.u32()?;
    let (w, h, d, mips, samples, arr, opts) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?);
    let mut td = TextureDescriptor::texture_2d(me(fmt, "pixel format")?, w.max(1), h.max(1), false);
    td.texture_type = me(ty, "texture type")?;
    td.depth = d.max(1); td.mipmap_level_count = mips.max(1); td.sample_count = samples.max(1); td.array_length = arr.max(1);
    td.usage = me(usage, "texture usage")?;
    td.resource_options = ResourceOptions::from_raw(opts).map_err(|e| format!("{e:?}"))?;
    Ok(td)
}

enum Obj {
    Buffer(Buffer, #[allow(dead_code)] Option<Mapping>),
    Library(Library),
    Function(Function),
    ComputePso(ComputePipelineState),
    Texture(Texture),
    /// a texture over an IOSurface: the texture, then the buffer over the surface's memory, then the mapping (dropped in this order)
    SurfaceTexture(Texture, #[allow(dead_code)] Buffer, #[allow(dead_code)] Mapping),
    Sampler(SamplerState),
    RenderPso(RenderPipelineState),
    DepthStencil(DepthStencilState),
    Encoder(ArgumentEncoder),
    Handle(FunctionHandle),
    FnTable(VisibleFunctionTable),
    DynLib(metal2vulkan_runtime::DynamicLibrary),
}

/// a pmw_stencil of the wire
fn stencil_desc(r: &mut Rd) -> Res<StencilDescriptor> {
    let mut s = StencilDescriptor::default();
    s.stencil_compare_function = me(r.u32()?, "compare function")?;
    s.stencil_failure_operation = me(r.u32()?, "stencil operation")?;
    s.depth_failure_operation = me(r.u32()?, "stencil operation")?;
    s.depth_stencil_pass_operation = me(r.u32()?, "stencil operation")?;
    s.read_mask = r.u32()?;
    s.write_mask = r.u32()?;
    Ok(s)
}

/// a Metal enum value of the wire (u32) as the translator's type
fn me<T: TryFrom<u32>>(v: u32, what: &str) -> Res<T> { T::try_from(v).map_err(|_| format!("{what} {v} not known")) }

/* Metal Shading Language to AIR bitcode: pear-msl (pearOS-bsd/Metal compiler/, BSD: clang with the front end of reef-src), a process of its own next to
 * this one ($PEAR_MSL for another path).  It keeps LLVM (Apache-2.0) out of this GPL-2.0 program, and a source that crashes clang ends only that compile.
 * -> (bitcode, warnings); the error is the compiler's diagnostics, as MTLLibraryErrorCompileFailure carries them on a Mac. */
fn compile_msl(args: &[String], source: &[u8]) -> Res<(Vec<u8>, Vec<u8>)> {
    use std::process::{Command, Stdio};
    let path = match std::env::var_os("PEAR_MSL") {
        Some(p) => std::path::PathBuf::from(p),
        None => std::env::current_exe().map_err(|e| e.to_string())?.with_file_name("pear-msl"),
    };
    let mut child = Command::new(&path).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        .map_err(|e| format!("newLibraryWithSource: no Metal compiler ({}: {e})", path.display()))?;
    let mut input = child.stdin.take().ok_or("no stdin")?;
    let output = std::thread::scope(|s| {
        s.spawn(move || { let _ = input.write_all(source); });	/* dropped at the end: the compiler sees the end of the source */
        child.wait_with_output()
    }).map_err(|e| format!("pear-msl: {e}"))?;
    if output.status.success() { return Ok((output.stdout, output.stderr)); }
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    if output.status.code() == Some(1) && !log.is_empty() { return Err(log); }
    Err(format!("the Metal compiler failed ({})\n{log}", output.status))
}

struct Session {
    objs: HashMap<u64, Obj>,
    queues: HashMap<u64, CommandQueue>,
    subs: HashMap<u64, CommandBuffer>,
    next: u64,
    /// command buffers committed and maybe not done: as in Metal, a command buffer keeps the resources it uses until it completes, so an
    /// object released meanwhile (and the shared memory or IOSurface mapping it holds) waits in `released` until every one of them is done
    inflight: Vec<CommandBuffer>,
    released: Vec<Obj>,
}

impl Session {
    fn prune(&mut self) {
        self.inflight.retain(|cb| !matches!(cb.status(), CommandBufferStatus::Completed | CommandBufferStatus::Error));
        if self.inflight.is_empty() { self.released.clear(); }
    }
}

impl Drop for Session {
    /// the client went (it exited or was killed): the GPU may still read and write its memory; wait before the mappings go
    fn drop(&mut self) {
        for cb in &self.inflight { let _ = cb.wait_until_completed_for(Duration::from_secs(30)); }
    }
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        if self.p + n > self.b.len() {
            return Err("a short message".into());
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u16(&mut self) -> Res<u16> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Res<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Res<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Res<f32> { Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Res<f64> { Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn cstr(&mut self) -> Res<String> {
        let rest = &self.b[self.p..];
        let n = rest.iter().position(|&c| c == 0).ok_or("a string without NUL")?;
        let s = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.p += n + 1;
        Ok(s)
    }
    fn left(&self) -> usize { self.b.len() - self.p }
    fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.p..];
        self.p = self.b.len();
        s
    }
}

fn size3(r: &mut Rd) -> Res<Size> { Ok(Size::new(r.u64()?, r.u64()?, r.u64()?)) }
/* MTLLoadAction 0 dontCare, 1 load, 2 clear; MTLStoreAction 0 dontCare, 1 store (the others: store) */
fn load_action(v: u32) -> LoadAction { match v { 1 => LoadAction::Load, 2 => LoadAction::Clear, _ => LoadAction::DontCare } }
fn store_action(v: u32) -> StoreAction { if v == 0 { StoreAction::DontCare } else { StoreAction::Store } }

impl Session {
    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }
    fn texture(&self, h: u64) -> Res<&Texture> {
        match self.objs.get(&h) { Some(Obj::Texture(t)) | Some(Obj::SurfaceTexture(t, _, _)) => Ok(t), _ => Err(format!("{h} is not a texture")) }
    }
    fn function(&self, h: u64) -> Res<&Function> {
        match self.objs.get(&h) { Some(Obj::Function(f)) => Ok(f), _ => Err(format!("{h} is not a function")) }
    }
    /// the dynamic libraries a pipeline stage links: u32 count, then handles
    fn read_dynlibs(&self, r: &mut Rd) -> Res<metal2vulkan::pipeline::DynamicLibraries> {
        let n = r.u32()?;
        let mut libs = metal2vulkan::pipeline::DynamicLibraries::default();
        for _ in 0..n {
            let h = r.u64()?;
            match self.objs.get(&h) { Some(Obj::DynLib(d)) => libs = libs.with_preloaded(d.preloaded_library()), _ => return Err(format!("{h} is not a dynamic library")) }
        }
        Ok(libs)
    }
    fn with_dynlibs(&self, fd: metal2vulkan::pipeline::FunctionDescriptor, r: &mut Rd) -> Res<metal2vulkan::pipeline::FunctionDescriptor> {
        let libs = self.read_dynlibs(r)?;
        Ok(if libs.is_empty() { fd } else { fd.with_libraries(libs) })
    }
    fn buffer(&self, h: u64) -> Res<&Buffer> {
        match self.objs.get(&h) { Some(Obj::Buffer(b, _)) => Ok(b), _ => Err(format!("{h} is not a buffer")) }
    }

    fn handle(&mut self, op: u32, body: &[u8]) -> Res<Vec<u8>> {
        let mut r = Rd { b: body, p: 0 };
        let dev = device()?;
        let mut out = Vec::new();
        match op {
            HELLO => {
                let _client = r.u32()?;
                out.extend(VERSION.to_le_bytes());
                out.extend(0u64.to_le_bytes());
                out.extend(0u32.to_le_bytes());
                out.extend(dev.name().as_bytes());
                out.push(0);
            }
            LIMITS => out.extend(dev.properties().max_buffer_length.to_le_bytes()),
            RELEASE => {
                let h = r.u64()?;
                self.prune();
                if let Some(o) = self.objs.remove(&h) { if !self.inflight.is_empty() { self.released.push(o); } }
            }
            BUFFER_NEW => {
                let len = r.u64()?;
                let opts = ResourceOptions::from_raw(r.u64()?).map_err(|e| format!("{e:?}"))?;
                let name = r.cstr()?;
                let (buf, map) = if name.is_empty() {
                    (dev.new_buffer(len, opts).map_err(|e| format!("new_buffer: {e:?}"))?, None)
                } else {
                    let m = map_shm(&name, len as usize)?;
                    let ptr = NonNull::new(m.ptr.cast::<u8>()).ok_or("a null mapping")?;
                    // SAFETY: the mapping outlives the buffer (both live in this Obj, the buffer is dropped first by field order of use).
                    let mem = unsafe { HostMemory::new(ptr).assume_writable() };
                    let b = unsafe { dev.new_buffer_with_bytes_no_copy(mem, len, opts, None) }.map_err(|e| format!("new_buffer_with_bytes_no_copy: {e:?}"))?;
                    (b, Some(m))
                };
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(buf.gpu_address().0.to_le_bytes());
                self.objs.insert(h, Obj::Buffer(buf, map));
            }
            TEXTURE_IOSURFACE => {		/* pmw_texture_desc, pmw_iosurface_plane */
                let td = texture_desc(&mut r)?;
                let id = r.u32()?; let _plane = r.u32()?; let offset = r.u64()?; let bpr = r.u64()?; let planar = r.u32()? != 0; let _pad = r.u32()?;
                let (m, io) = map_iosurface(id)?;
                let ptr = NonNull::new(m.ptr.cast::<u8>()).ok_or("a null mapping")?;
                // SAFETY: the mapping outlives the buffer and the texture (all three live in this Obj, dropped texture first).
                let mem = unsafe { HostMemory::new(ptr).assume_writable() };
                let buf = unsafe { dev.new_buffer_with_bytes_no_copy(mem, m.len as u64, ResourceOptions::default(), None) }.map_err(|e| format!("IOSurface {id} buffer: {e:?}"))?;
                let t = buf.new_texture_with_iosurface_plane(&td, IoSurfacePlane::new(offset, bpr, planar))
                    .map_err(|e| format!("texture over IOSurface {id} ({}x{}, row {}): {e:?}", io.width, io.height, io.bytes_per_row))?;
                let hd = self.id();
                out.extend(hd.to_le_bytes());
                out.extend(t.gpu_resource_id().0.to_le_bytes());
                self.objs.insert(hd, Obj::SurfaceTexture(t, buf, m));
            }
            TEXTURE_NEW => {		/* pmw_texture_desc */
                let td = texture_desc(&mut r)?;
                let t = dev.new_texture(&td).map_err(|e| format!("new_texture: {e:?}"))?;
                let hd = self.id();
                out.extend(hd.to_le_bytes());
                out.extend(t.gpu_resource_id().0.to_le_bytes());
                self.objs.insert(hd, Obj::Texture(t));
            }
            TEXTURE_VIEW => {		/* u64 texture, u32 MTLPixelFormat: newTextureViewWithPixelFormat: */
                let th = r.u64()?; let fmt = r.u32()?;
                let v = self.texture(th)?.new_texture_view(me(fmt, "pixel format")?).map_err(|e| format!("new_texture_view: {e:?}"))?;
                let hd = self.id();
                out.extend(hd.to_le_bytes());
                out.extend(v.gpu_resource_id().0.to_le_bytes());
                self.objs.insert(hd, Obj::Texture(v));
            }
            BUFFER_TEXTURE => {		/* u64 buffer, u64 offset, u64 bytesPerRow, pmw_texture_desc: -[MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:] */
                let bh = r.u64()?; let off = r.u64()?; let bpr = r.u64()?;
                let td = texture_desc(&mut r)?;
                let t = self.buffer(bh)?.new_texture(&td, off, bpr).map_err(|e| format!("buffer new_texture: {e:?}"))?;
                let hd = self.id();
                out.extend(hd.to_le_bytes());
                out.extend(t.gpu_resource_id().0.to_le_bytes());
                self.objs.insert(hd, Obj::Texture(t));
            }
            TEXTURE_REPLACE | TEXTURE_GET => {
                let t = r.u64()?;
                let (x, y, z, w, h, d) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?, r.u64()?);
                let level = r.u32()? as u64; let slice = r.u32()? as u64; let bpr = r.u64()?; let bpi = r.u64()?;
                let region = Region::new_3d(x, y, z, w, h, d.max(1));
                let tex = self.texture(t)?;
                if op == TEXTURE_REPLACE {
                    tex.replace_region(region, level, slice, r.rest(), bpr, bpi).map_err(|e| format!("replace_region: {e:?}"))?;
                } else {
                    let mut bytes = vec![0u8; (if bpi > 0 { bpi * d.max(1) } else { bpr * h }) as usize];
                    tex.get_bytes(&mut bytes, bpr, bpi, region, level, slice).map_err(|e| format!("get_bytes: {e:?}"))?;
                    out = bytes;
                }
            }
            SAMPLER_NEW => {		/* pmw_sampler_desc */
                let mut sd = SamplerDescriptor::new();
                sd.min_filter = me(r.u32()?, "filter")?; sd.mag_filter = me(r.u32()?, "filter")?; sd.mip_filter = me(r.u32()?, "mip filter")?;
                sd.s_address_mode = me(r.u32()?, "address mode")?; sd.t_address_mode = me(r.u32()?, "address mode")?; sd.r_address_mode = me(r.u32()?, "address mode")?;
                sd.border_color = me(r.u32()?, "border colour")?; sd.normalized_coordinates = r.u32()? != 0; sd.compare_function = me(r.u32()?, "compare function")?;
                sd.max_anisotropy = r.u32()?.max(1); sd.lod_min_clamp = r.f32()?; sd.lod_max_clamp = r.f32()?;
                let st = dev.new_sampler_state(&sd).map_err(|e| format!("new_sampler_state: {e:?}"))?;
                let hd = self.id();
                out.extend(hd.to_le_bytes());
                out.extend(st.gpu_resource_id().0.to_le_bytes());
                self.objs.insert(hd, Obj::Sampler(st));
            }
            TEXTURE_VIEW_FULL => {		/* newTextureViewWithPixelFormat:textureType:levels:slices:swizzle: */
                let t = r.u64()?; let fmt = r.u32()?; let ty = r.u32()?; let swz = r.u32()? != 0;
                let (cr, cg, cb_, ca) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                let (l0, ln, s0, sn) = (r.u64()?, r.u64()?, r.u64()?, r.u64()?);
                let src = self.texture(t)?;
                let v = if swz {
                    let ch = TextureSwizzleChannels { red: me(cr, "swizzle")?, green: me(cg, "swizzle")?, blue: me(cb_, "swizzle")?, alpha: me(ca, "swizzle")? };
                    src.new_texture_view_with_swizzle(me(fmt, "pixel format")?, me(ty, "texture type")?, l0..l0 + ln, s0..s0 + sn, ch)
                } else {
                    src.new_texture_view_with_levels_slices(me(fmt, "pixel format")?, me(ty, "texture type")?, l0..l0 + ln, s0..s0 + sn)
                }.map_err(|e| format!("texture view: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(v.gpu_resource_id().0.to_le_bytes());
                self.objs.insert(h, Obj::Texture(v));
            }
            ARGENC_NEW => {		/* u64 function, u32 buffer index */
                let fh = r.u64()?; let index = r.u32()?;
                let enc = self.function(fh)?.new_argument_encoder_with_buffer_index(index).map_err(|e| format!("argument encoder: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes()); out.extend(enc.encoded_length().to_le_bytes()); out.extend(enc.alignment().to_le_bytes());
                self.objs.insert(h, Obj::Encoder(enc));
            }
            ARGENC_ARGS => {		/* u32 n, n x {u32 dataType, index, arrayLength, access, textureType, constantBlockAlignment} */
                let n = r.u32()?;
                if n > 1024 { return Err("too many argument descriptors".into()); }
                let mut args = Vec::new();
                for _ in 0..n {
                    let dt = r.u32()?; let index = r.u32()?;
                    let mut d = ArgumentDescriptor::new(me(dt, "data type")?, index);
                    d.array_length = r.u32()?; d.access = me(r.u32()?, "access")?; d.texture_type = me(r.u32()?, "texture type")?; d.constant_block_alignment = r.u32()?;
                    args.push(d);
                }
                let enc = dev.new_argument_encoder_with_arguments(&args).map_err(|e| format!("argument encoder: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes()); out.extend(enc.encoded_length().to_le_bytes()); out.extend(enc.alignment().to_le_bytes());
                self.objs.insert(h, Obj::Encoder(enc));
            }
            ARGENC_SET => {		/* u64 encoder, u64 argument buffer, u64 offset, u32 kind (0 buffer, 1 texture, 2 sampler, 3 where is the constant), u32 index, u64 object, u64 object offset */
                let eh = r.u64()?; let ab = r.u64()?; let aoff = r.u64()?; let kind = r.u32()?; let index = r.u32()?; let h = r.u64()?; let off = r.u64()?;
                let mut enc = match self.objs.get(&eh) { Some(Obj::Encoder(x)) => x.clone(), _ => return Err(format!("{eh} is not an argument encoder")) };
                let target = self.buffer(ab)?;
                let e = |x: metal2vulkan_runtime::Error| format!("argument encoder: {x:?}");
                enc.set_argument_buffer(Some(target), aoff).map_err(e)?;
                match kind {
                    0 => { let b = if h == 0 { None } else { Some(self.buffer(h)?) }; enc.set_buffer(b, off, index).map_err(e)?; }
                    1 => { let t = if h == 0 { None } else { Some(self.texture(h)?) }; enc.set_texture(t, index).map_err(e)?; }
                    2 => { let x = match self.objs.get(&h) { Some(Obj::Sampler(x)) => Some(x), _ if h == 0 => None, _ => return Err(format!("{h} is not a sampler")) }; enc.set_sampler_state(x, index).map_err(e)?; }
                    3 => {
                        let at = enc.constant_data(index).map_err(e)?.as_ptr() as u64;
                        let base = target.contents().ok_or("the argument buffer has no contents")?.as_ptr() as u64;
                        out.extend((at - base).to_le_bytes());
                    }
                    _ => return Err(format!("argument kind {kind}")),
                }
            }
            DEPTH_STENCIL_NEW => {		/* pmw_depth_stencil_desc */
                let mut dd = DepthStencilDescriptor::default();
                dd.depth_compare_function = me(r.u32()?, "compare function")?;
                dd.depth_write_enabled = r.u32()? != 0;
                dd.front_face_stencil = stencil_desc(&mut r)?;
                dd.back_face_stencil = stencil_desc(&mut r)?;
                let st = dev.new_depth_stencil_state(&dd).map_err(|e| format!("new_depth_stencil_state: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                self.objs.insert(h, Obj::DepthStencil(st));
            }
            RENDER_PSO_NEW => {		/* pmw_render_desc */
                let vf = r.u64()?; let ff = r.u64()?;
                let samples = r.u32()?; let depth = r.u32()?; let stencil = r.u32()?; let _pad = r.u32()?;
                let mut vfd = self.function(vf)?.function_descriptor();
                let mut ffd = if ff != 0 { Some(self.function(ff)?.function_descriptor()) } else { None };
                let mut desc = RenderPipelineDescriptor::new(StageSource::Function(vfd.clone()));
                for i in 0..8 {
                    let fmt = r.u32()?; let blend = r.u32()?;
                    let (sr, dr, ro, sa, da, ao, mask) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                    if fmt == 0 { continue; }
                    let mut c = ColorAttachmentDescriptor::new(me(fmt, "pixel format")?);
                    c.blending_enabled = blend != 0;
                    c.source_rgb_blend_factor = me(sr, "blend factor")?; c.destination_rgb_blend_factor = me(dr, "blend factor")?; c.rgb_blend_operation = me(ro, "blend operation")?;
                    c.source_alpha_blend_factor = me(sa, "blend factor")?; c.destination_alpha_blend_factor = me(da, "blend factor")?; c.alpha_blend_operation = me(ao, "blend operation")?;
                    c.write_mask = me(mask, "write mask")?;
                    desc.color_attachments[i] = Some(c);
                }
                if depth != 0 { desc.depth_format = Some(me(depth, "depth format")?); }
                if stencil != 0 { desc.stencil_format = Some(me(stencil, "stencil format")?); }
                desc.raster_sample_count = samples.max(1);
                /* an optional vertex descriptor after pmw_render_desc: u32 n, n x {u32 attribute index, MTLVertexFormat, offset, buffer index}, u32 m, m x {u32 buffer index, stride, MTLVertexStepFunction, step rate} */
                if r.p + 4 <= r.b.len() {
                    let mut vd = VertexDescriptor::new();
                    for _ in 0..r.u32()? {
                        let (ix, fmt, off, buf) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                        vd.attributes.insert(ix, VertexAttributeDescriptor::new(me(fmt, "vertex format")?, off, buf));
                    }
                    for _ in 0..r.u32()? {
                        let (buf, stride, step, rate) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
                        let mut l = VertexBufferLayoutDescriptor::new(Some(stride));
                        l.step_function = me(step, "vertex step function")?; l.step_rate = rate.max(1);
                        vd.layouts.insert(buf, l);
                    }
                    if !vd.attributes.is_empty() { desc.vertex_descriptor = Some(vd); }
                }
                /* optional: the linked functions of the vertex and the fragment stage (MTLLinkedFunctions): u32 count, function handles */
                for stage in 0..2 {
                    if r.p + 4 > r.b.len() { break; }
                    let n = r.u32()?;
                    let mut lf = metal2vulkan::pipeline::LinkedFunctions::new();
                    for _ in 0..n { let h = r.u64()?; lf = lf.with_function(self.function(h)?.linked_function()); }
                    if n > 0 {
                        if stage == 0 { vfd = vfd.with_linked(lf); } else if let Some(f) = ffd.take() { ffd = Some(f.with_linked(lf)); }
                    }
                }
                /* optional: the dynamic libraries of the vertex and the fragment stage (vertexPreloadedLibraries, fragmentPreloadedLibraries, the libraries of the functions' compile options): u32 count, handles */
                for stage in 0..2 {
                    if r.p + 4 > r.b.len() { break; }
                    if stage == 0 { vfd = self.with_dynlibs(vfd, &mut r)?; } else if let Some(f) = ffd.take() { ffd = Some(self.with_dynlibs(f, &mut r)?); } else { self.read_dynlibs(&mut r)?; }
                }
                desc.vertex = StageSource::Function(vfd);
                desc.fragment = ffd.map(StageSource::Function);
                let pso = dev.new_render_pipeline_state(&desc, &PipelineOptions::default()).map_err(|e| format!("render pipeline: {e:?}"))?;
                let hd = self.id();
                out.extend(hd.to_le_bytes());
                self.objs.insert(hd, Obj::RenderPso(pso));
            }
            LIBRARY_NEW | LIBRARY_FILE => {
                let file_bytes;
                let bytes = if op == LIBRARY_FILE {
                    let path = r.cstr()?;
                    file_bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
                    &file_bytes[..]
                } else { r.rest() };
                /* a metallib container ("MTLB"), or AIR bitcode alone (the bitcode wrapper 0x0b17c0de or "BC"): what a compiler without the container step gives */
                let lib = if bytes.starts_with(b"MTLB") || !(bytes.starts_with(&[0xde, 0xc0, 0x17, 0x0b]) || bytes.starts_with(b"BC")) {
                    dev.new_library_with_data(bytes).map_err(|e| format!("new_library_with_data: {e:?}"))?
                } else {
                    let air = metal2vulkan::library::Library::from_air(bytes).map_err(|e| format!("AIR: {e:?}"))?;
                    dev.new_library_with_compile_library(air)
                };
                let names = lib.function_names();
                let h = self.id();
                out.extend(h.to_le_bytes());
                for n in names { out.extend(n.as_bytes()); out.push(0); }
                self.objs.insert(h, Obj::Library(lib));
            }
            LIBRARY_SOURCE => {
                /* newLibraryWithSource: (pmw.h PMW_LIBRARY_SOURCE): pear-msl makes AIR bitcode of the source, which is loaded as bare AIR */
                let version = r.u32()?;
                let flags = r.u32()?;
                let n = r.u32()?;
                let mut args = Vec::new();
                if version != 0 { args.push("--std".to_string()); args.push(format!("{}.{}", version >> 16, version & 0xffff)); }
                if flags & 1 != 0 { args.push("--no-fast-math".to_string()); }
                for _ in 0..n { args.push("-D".to_string()); args.push(r.cstr()?); }
                // dynamic libraries: flags & 2 = MTLLibraryTypeDynamic, then its install name; flags & 4 = linked against dynamic libraries (MTLCompileOptions.libraries): u32 count, the install names
                let install = if flags & 2 != 0 { Some(r.cstr()?) } else { None };
                let mut links = Vec::new();
                if flags & 4 != 0 { for _ in 0..r.u32()? { links.push(r.cstr()?); } }
                if install.is_some() { args.push("--dynamic".to_string()); }
                for l in &links { args.push("--link".to_string()); args.push(l.clone()); }
                let (air, warnings) = compile_msl(&args, r.rest())?;
                let air = metal2vulkan::library::Library::from_air(&air).map_err(|e| format!("AIR: {e:?}"))?;
                let lib = match &install {
                    // a dynamic library is a metallib of file type 2 (Apple's container: its exports share the one module, HDYN names it and what it links against)
                    Some(name) => {
                        let exports: Vec<String> = air.functions().map(|i| i.name.to_string()).collect();
                        if exports.is_empty() { return Err("a dynamic library exports nothing: mark its functions [[visible]]".into()); }
                        let module = metal2vulkan_devtools::metallib::wrap(air.bytes());
                        let functions: Vec<metal2vulkan_devtools::metallib::MtlbFunction> = exports.iter().map(|n| metal2vulkan_devtools::metallib::MtlbFunction {
                            name: n, type_code: 3, bitcode: module.clone(), constants: Vec::new(), public: Vec::new(), tags: Vec::new() }).collect();
                        let linkage = metal2vulkan_devtools::metallib::MtlbLinkage { dynamic: true, install_name: Some(name), dependencies: links.iter().map(|l| l.as_str()).collect(), imports: Vec::new() };
                        dev.new_library_with_data(&metal2vulkan_devtools::metallib::metallib_linked(&functions, &linkage)).map_err(|e| format!("dynamic library: {e:?}"))?
                    }
                    None => dev.new_library_with_compile_library(air),
                };
                let names = lib.function_names();
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend((warnings.len() as u32).to_le_bytes());
                out.extend(&warnings);
                for n in names { out.extend(n.as_bytes()); out.push(0); }
                self.objs.insert(h, Obj::Library(lib));
            }
            DYNLIB_NEW => {		/* u64 library -> u64 handle: newDynamicLibrary:error: */
                let lh = r.u64()?;
                let lib = match self.objs.get(&lh) { Some(Obj::Library(l)) => l, _ => return Err(format!("{lh} is not a library")) };
                let dl = dev.new_dynamic_library(lib).map_err(|e| format!("new_dynamic_library: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                self.objs.insert(h, Obj::DynLib(dl));
            }
            DYNLIB_FILE => {		/* path -> u64 handle, install name: newDynamicLibraryWithURL:error: (the answer of a failure is the error's text) */
                let path = r.cstr()?;
                let dl = dev.new_dynamic_library_with_url(std::path::Path::new(&path)).map_err(|e| format!("new_dynamic_library_with_url: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(dl.install_name().as_bytes()); out.push(0);
                self.objs.insert(h, Obj::DynLib(dl));
            }
            DYNLIB_SERIALIZE => {	/* u64 dynamic library, path -> nothing: serializeToURL:error: */
                let h = r.u64()?; let path = r.cstr()?;
                match self.objs.get(&h) { Some(Obj::DynLib(d)) => d.serialize_to_url(std::path::Path::new(&path)).map_err(|e| format!("serialize_to_url: {e:?}"))?, _ => return Err(format!("{h} is not a dynamic library")) }
            }
            FUNCTION_NEW => {
                let lh = r.u64()?;
                let name = r.cstr()?;
                let lib = match self.objs.get(&lh) { Some(Obj::Library(l)) => l, _ => return Err(format!("{lh} is not a library")) };
                // optional: the function constant values (newFunctionWithName:constantValues:): u32 count, then per value u8 kind (0: by index, u32 index; 1: by name,
                // a C string), u32 MTLDataType, u32 byte count, the bytes (PearMetalDriver reads them from MTLFunctionConstantValues' indexed and named arrays)
                let f = if r.p < r.b.len() {
                    let n = r.u32()?;
                    let mut cv = metal2vulkan::library::FunctionConstantValues::defaults();
                    for _ in 0..n {
                        let kind = r.take(1)?[0];
                        let (idx, nm) = if kind == 0 { (Some(r.u32()?), None) } else { (None, Some(r.cstr()?)) };
                        let raw = r.u32()?;
                        let len = r.u32()? as usize;
                        let bytes = r.take(len)?.to_vec();
                        let ty = metal::DataType::ALL.iter().copied().find(|d| d.as_raw() as u32 == raw).ok_or(format!("function constant: unknown MTLDataType {raw}"))?;
                        let v = metal2vulkan::library::FunctionConstantValue::new(ty, bytes);
                        cv = match (idx, nm) { (Some(i), _) => cv.with_index(i, v), (_, Some(s)) => cv.with_name(s, v), _ => cv };
                    }
                    let mut d = metal2vulkan_runtime::FunctionDescriptor::new(&name);
                    d.constant_values = if n > 0 || r.p >= r.b.len() { Some(cv) } else { None };
                    if r.p < r.b.len() { let sn = r.cstr()?; if !sn.is_empty() { d = d.with_specialized_name(sn); } }	// MTLFunctionDescriptor.specializedName (optional, after the values)
                    lib.new_function_with_descriptor(&d).map_err(|e| format!("new_function_with_descriptor {name}: {e:?}"))?
                } else {
                    lib.new_function_with_name(&name).map_err(|e| format!("new_function_with_name {name}: {e:?}"))?
                };
                let t = match f.function_type().map(|t| format!("{t:?}")).unwrap_or_default().as_str() { "Vertex" => 1u32, "Fragment" => 2, "Kernel" => 3, "Visible" => 5, "Intersection" => 6, "Mesh" => 7, "Object" => 8, _ => 0 };
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(t.to_le_bytes());
                self.objs.insert(h, Obj::Function(f));
            }
            COMPUTE_PSO_NEW => {
                let fh = r.u64()?;
                // optional: the linked functions of the kernel (MTLLinkedFunctions): u32 n, n function handles (`functions`), u32 m, m handles (`privateFunctions`)
                let mut fd = self.function(fh)?.function_descriptor();
                if r.p + 4 <= r.b.len() {
                    let mut lf = metal2vulkan::pipeline::LinkedFunctions::new();
                    let n = r.u32()?;
                    for _ in 0..n { let h = r.u64()?; lf = lf.with_function(self.function(h)?.linked_function()); }
                    let m = if r.p + 4 <= r.b.len() { r.u32()? } else { 0 };
                    for _ in 0..m { let h = r.u64()?; lf = lf.with_private_function(self.function(h)?.linked_function()); }
                    if n + m > 0 { fd = fd.with_linked(lf); }
                    // the dynamic libraries it links (preloadedLibraries, and the libraries of its library's compile options): u32 count, handles
                    if r.p + 4 <= r.b.len() { fd = self.with_dynlibs(fd, &mut r)?; }
                }
                let desc = ComputePipelineDescriptor::new(StageSource::Function(fd));
                let pso = dev.new_compute_pipeline_state(&desc, &PipelineOptions::default()).map_err(|e| format!("compute pipeline: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(pso.max_total_threads_per_threadgroup().to_le_bytes());
                out.extend(pso.thread_execution_width().to_le_bytes());
                out.extend(pso.static_threadgroup_memory_length().to_le_bytes());
                self.objs.insert(h, Obj::ComputePso(pso));
            }
            FUNCTION_HANDLE => {	/* u64 pipeline, u64 function [, u32 MTLRenderStages: the pipeline is a render pipeline] -> u32 found, u64 handle (functionHandleWithFunction:[stage:]) */
                let ph = r.u64()?; let fh = r.u64()?;
                let stage = if r.left() >= 4 { Some(r.u32()?) } else { None };
                let func = self.function(fh)?;
                let got = match (self.objs.get(&ph), stage) {
                    (Some(Obj::ComputePso(p)), None) => p.function_handle(func),
                    (Some(Obj::RenderPso(p)), Some(st)) => p.function_handle(func, me(st, "render stages")?),
                    _ => return Err(format!("{ph} is not a pipeline of that kind")),
                }.map_err(|e| format!("function handle: {e:?}"))?;
                match got {
                    Some(fhd) => { let h = self.id(); out.extend(1u32.to_le_bytes()); out.extend(h.to_le_bytes()); self.objs.insert(h, Obj::Handle(fhd)); }
                    None => { out.extend(0u32.to_le_bytes()); out.extend(0u64.to_le_bytes()); }
                }
            }
            VFT_NEW => {		/* u64 pipeline, u64 function count [, u32 MTLRenderStages] -> u64 table, u64 resource id, u64 allocated size */
                let ph = r.u64()?; let n = r.u64()?;
                let stage = if r.left() >= 4 { Some(r.u32()?) } else { None };
                let d = VisibleFunctionTableDescriptor::new(n);
                let t = match (self.objs.get(&ph), stage) {
                    (Some(Obj::ComputePso(p)), None) => p.new_visible_function_table(&d),
                    (Some(Obj::RenderPso(p)), Some(st)) => p.new_visible_function_table(&d, me(st, "render stages")?),
                    _ => return Err(format!("{ph} is not a pipeline of that kind")),
                }.map_err(|e| format!("visible function table: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(t.gpu_resource_id().0.to_le_bytes());
                out.extend(t.allocated_size().to_le_bytes());
                self.objs.insert(h, Obj::FnTable(t));
            }
            VFT_SET => {		/* u64 table, u32 first, u32 n, n x u64 function handle (0: null entry) */
                let th = r.u64()?; let first = r.u32()?; let n = r.u32()?;
                let mut hs = Vec::new();
                for _ in 0..n { hs.push(r.u64()?); }
                let table = match self.objs.get(&th) { Some(Obj::FnTable(t)) => t, _ => return Err(format!("{th} is not a function table")) };
                let mut fs: Vec<Option<&FunctionHandle>> = Vec::new();
                for h in &hs { fs.push(if *h == 0 { None } else { match self.objs.get(h) { Some(Obj::Handle(f)) => Some(f), _ => return Err(format!("{h} is not a function handle")) } }); }
                table.set_functions(&fs, first).map_err(|e| format!("set_functions: {e:?}"))?;
            }
            COMMIT => {
                let qid = r.u64()?;
                if !self.queues.contains_key(&qid) {
                    let q = dev.new_command_queue().map_err(|e| format!("new_command_queue: {e:?}"))?;
                    self.queues.insert(qid, q);
                }
                let cb = self.queues[&qid].command_buffer().map_err(|e| format!("command_buffer: {e:?}"))?;
                self.encode(&cb, r.rest())?;
                cb.commit().map_err(|e| format!("commit: {e:?}"))?;
                self.prune();
                self.inflight.push(cb.clone());
                let sid = self.id();
                self.subs.insert(sid, cb);
                out.extend(sid.to_le_bytes());
            }
            WAIT => unreachable!("WAIT is answered by its own thread (serve)"),
            _ => return Err(format!("unknown request {op}")),
        }
        Ok(out)
    }

    /// The command list of one command buffer (pmw.h `pmw_cmd_code`): one encoder at a time, in order.
    fn encode(&self, cb: &CommandBuffer, list: &[u8]) -> Res<()> {
        let mut r = Rd { b: list, p: 0 };
        let mut compute = None;
        let mut blit = None;
        let mut render = None;
        let e = |x: metal2vulkan_runtime::Error| format!("{x:?}");
        while r.p < list.len() {
            let code = r.u16()?;
            let size = r.u16()? as usize;
            if size < 4 { return Err("a command record shorter than its header".into()); }
            let body = r.take(size - 4)?;
            let mut a = Rd { b: body, p: 0 };
            match code {
                C_COMPUTE_BEGIN => compute = Some(cb.compute_command_encoder().map_err(e)?),
                C_BLIT_BEGIN => blit = Some(cb.blit_command_encoder().map_err(e)?),
                C_RENDER_BEGIN => {		/* pmw_render_pass */
                    let mut pass = RenderPassDescriptor::new();
                    for i in 0..8 {
                        let t = a.u64()?; let level = a.u64()?; let slice = a.u64()?; let load = a.u32()?; let store = a.u32()?;
                        let c = [a.f64()?, a.f64()?, a.f64()?, a.f64()?];
                        if t == 0 { continue; }
                        let ca = &mut pass.color_attachments[i];
                        ca.texture = Some(self.texture(t)?.clone()); ca.level = level; ca.slice = slice;
                        ca.load_action = load_action(load); ca.store_action = store_action(store);
                        ca.clear_color = ClearColor::new(c[0], c[1], c[2], c[3]);
                    }
                    let dt = a.u64()?; let dl = a.u32()?; let ds = a.u32()?; let dc = a.f64()?;
                    if dt != 0 { let da = &mut pass.depth_attachment; da.texture = Some(self.texture(dt)?.clone()); da.load_action = load_action(dl); da.store_action = store_action(ds); da.clear_depth = dc; }
                    let st = a.u64()?; let sl = a.u32()?; let ss = a.u32()?; let sc = a.u32()?;
                    if st != 0 { let sa = &mut pass.stencil_attachment; sa.texture = Some(self.texture(st)?.clone()); sa.load_action = load_action(sl); sa.store_action = store_action(ss); sa.clear_stencil = sc; }
                    /* visibilityResultBuffer and visibilityResultType (a driver older than this field sends a shorter record) */
                    a.u32()?;
                    if a.p + 16 <= a.b.len() {
                        let vb = a.u64()?; let vt = a.u32()?;
                        if vb != 0 {
                            pass.visibility_result_buffer = Some(self.buffer(vb)?.clone());
                            pass.visibility_result_type = if vt == 1 { VisibilityResultType::Accumulate } else { VisibilityResultType::Reset };
                        }
                    }
                    render = Some(cb.render_command_encoder(&pass).map_err(e)?);
                }
                C_END => {
                    if let Some(c) = compute.take() { c.end_encoding().map_err(e)?; }
                    if let Some(b) = blit.take() { b.end_encoding().map_err(e)?; }
                    if let Some(rr) = render.take() { rr.end_encoding().map_err(e)?; }
                }
                C_SET_RENDER_PSO => {
                    let h = a.u64()?;
                    let pso = match self.objs.get(&h) { Some(Obj::RenderPso(p)) => p, _ => return Err(format!("{h} is not a render pipeline")) };
                    render.as_mut().ok_or("no render encoder")?.set_render_pipeline_state(pso).map_err(e)?;
                }
                C_SET_TEXTURE => {
                    let stage = a.u32()?; let index = a.u32()?; let h = a.u64()?;
                    let t = if h == 0 { None } else { Some(self.texture(h)?) };
                    match stage {
                        0 => { compute.as_mut().ok_or("no compute encoder")?.set_texture(t, index).map_err(e)?; }
                        1 => { render.as_mut().ok_or("no render encoder")?.set_vertex_texture(t, index).map_err(e)?; }
                        _ => { render.as_mut().ok_or("no render encoder")?.set_fragment_texture(t, index).map_err(e)?; }
                    }
                }
                C_SET_SAMPLER => {
                    let stage = a.u32()?; let index = a.u32()?; let h = a.u64()?;
                    let smp = match self.objs.get(&h) { Some(Obj::Sampler(x)) => Some(x), _ if h == 0 => None, _ => return Err(format!("{h} is not a sampler")) };
                    match stage {
                        0 => { compute.as_mut().ok_or("no compute encoder")?.set_sampler_state(smp, index).map_err(e)?; }
                        1 => { render.as_mut().ok_or("no render encoder")?.set_vertex_sampler_state(smp, index).map_err(e)?; }
                        _ => { render.as_mut().ok_or("no render encoder")?.set_fragment_sampler_state(smp, index).map_err(e)?; }
                    }
                }
                C_SET_VIEWPORT => {
                    let v = Viewport { origin_x: a.f64()?, origin_y: a.f64()?, width: a.f64()?, height: a.f64()?, znear: a.f64()?, zfar: a.f64()? };
                    render.as_mut().ok_or("no render encoder")?.set_viewport(v).map_err(e)?;
                }
                C_SET_SCISSOR => {
                    let sr = ScissorRect { x: a.u64()?, y: a.u64()?, width: a.u64()?, height: a.u64()? };
                    render.as_mut().ok_or("no render encoder")?.set_scissor_rect(sr).map_err(e)?;
                }
                C_SET_VISIBILITY => {
                    let m = a.u32()?; a.u32()?; let off = a.u64()?;
                    let mode = match m { 0 => VisibilityResultMode::Disabled, 1 => VisibilityResultMode::Boolean, 2 => VisibilityResultMode::Counting, _ => return Err(format!("visibility mode {m} not known")) };
                    render.as_mut().ok_or("no render encoder")?.set_visibility_result_mode(mode, off).map_err(e)?;
                }
                C_SET_CULL => {
                    let cull = a.u32()?; let wind = a.u32()?;
                    let enc = render.as_mut().ok_or("no render encoder")?;
                    enc.set_cull_mode(me(cull, "cull mode")?); enc.set_front_facing_winding(me(wind, "winding")?);
                }
                C_DISPATCH_INDIRECT => {
                    let b = a.u64()?; let off = a.u64()?; let t = size3(&mut a)?;
                    compute.as_mut().ok_or("no compute encoder")?.dispatch_threadgroups_indirect(self.buffer(b)?, off, t).map_err(e)?;
                }
                C_DRAW_INDIRECT => {
                    let prim = a.u32()?; let _pad = a.u32()?; let b = a.u64()?; let off = a.u64()?;
                    let pt: metal::PrimitiveType = me(prim, "primitive")?;
                    render.as_mut().ok_or("no render encoder")?.draw_primitives_indirect(pt, self.buffer(b)?, off).map_err(e)?;
                }
                C_DRAW_INDEXED_INDIRECT => {
                    let prim = a.u32()?; let it = a.u32()?; let ib = a.u64()?; let iboff = a.u64()?; let b = a.u64()?; let off = a.u64()?;
                    let pt: metal::PrimitiveType = me(prim, "primitive")?;
                    render.as_mut().ok_or("no render encoder")?.draw_indexed_primitives_indirect(pt, me(it, "index type")?, self.buffer(ib)?, iboff, self.buffer(b)?, off).map_err(e)?;
                }
                C_SET_LINE_WIDTH => {
                    let w = a.f32()?;
                    render.as_mut().ok_or("no render encoder")?.set_line_width(w).map_err(e)?;
                }
                C_USE_RESOURCE => {	/* u32 encoder (0 compute, 1 render), u32 MTLResourceUsage, u32 MTLRenderStages, u32 texture?, u64 handle */
                    let kind = a.u32()?; let usage = a.u32()?; let stages = a.u32()?; let is_tex = a.u32()? != 0; let h = a.u64()?;
                    let res = if is_tex { ResourceRef::Texture(self.texture(h)?) } else { ResourceRef::Buffer(self.buffer(h)?) };
                    let usage: metal::ResourceUsage = me(usage, "resource usage")?;
                    if kind == 0 {
                        compute.as_mut().ok_or("no compute encoder")?.use_resource(res, usage).map_err(e)?;
                    } else {
                        render.as_mut().ok_or("no render encoder")?.use_resource(res, usage, me(stages, "render stages")?).map_err(e)?;
                    }
                }
                C_SET_DEPTH_STENCIL => {
                    let h = a.u64()?;
                    let st = match self.objs.get(&h) { Some(Obj::DepthStencil(x)) => Some(x), _ if h == 0 => None, _ => return Err(format!("{h} is not a depth stencil state")) };
                    render.as_mut().ok_or("no render encoder")?.set_depth_stencil_state(st).map_err(e)?;
                }
                C_SET_STENCIL_REF => {
                    let front = a.u32()?; let back = a.u32()?;
                    render.as_mut().ok_or("no render encoder")?.set_stencil_reference_values(front, back);
                }
                C_SET_BLEND_COLOR => {
                    let (r_, g, b, al) = (a.f32()?, a.f32()?, a.f32()?, a.f32()?);
                    render.as_mut().ok_or("no render encoder")?.set_blend_color(r_, g, b, al);
                }
                C_SET_FILL_MODE => {
                    let m = a.u32()?;
                    render.as_mut().ok_or("no render encoder")?.set_triangle_fill_mode(me(m, "fill mode")?).map_err(e)?;
                }
                C_SET_DEPTH_BIAS => {
                    let (bias, slope, clamp) = (a.f32()?, a.f32()?, a.f32()?);
                    render.as_mut().ok_or("no render encoder")?.set_depth_bias(bias, slope, clamp).map_err(e)?;
                }
                C_SET_DEPTH_CLIP => {
                    let m = a.u32()?;
                    render.as_mut().ok_or("no render encoder")?.set_depth_clip_mode(me(m, "depth clip mode")?).map_err(e)?;
                }
                C_COPY_TEX_TEX => {
                    let t = a.u64()?; let slice = a.u64()?; let level = a.u64()?; let o = Origin::new(a.u64()?, a.u64()?, a.u64()?); let sz = size3(&mut a)?;
                    let d = a.u64()?; let dslice = a.u64()?; let dlevel = a.u64()?; let doff = Origin::new(a.u64()?, a.u64()?, a.u64()?);
                    blit.as_mut().ok_or("no blit encoder")?.copy_from_texture_to_texture(self.texture(t)?, slice, level, o, sz, self.texture(d)?, dslice, dlevel, doff).map_err(e)?;
                }
                C_COPY_TEXTURE => {
                    let t = a.u64()?; let d = a.u64()?;
                    blit.as_mut().ok_or("no blit encoder")?.copy_texture(self.texture(t)?, self.texture(d)?).map_err(e)?;
                }
                C_GEN_MIPMAPS => {
                    let t = a.u64()?;
                    blit.as_mut().ok_or("no blit encoder")?.generate_mipmaps(self.texture(t)?).map_err(e)?;
                }
                C_DRAW => {
                    let prim = a.u32()?; let _pad = a.u32()?; let start = a.u64()?; let count = a.u64()?; let inst = a.u64()?; let base = a.u64()?;
                    let pt: metal::PrimitiveType = me(prim, "primitive")?;
                    render.as_mut().ok_or("no render encoder")?.draw_primitives(pt, start as u32, count as u32, inst.max(1) as u32, base as u32).map_err(e)?;
                }
                C_DRAW_INDEXED => {
                    let prim = a.u32()?; let it = a.u32()?; let count = a.u64()?; let ib = a.u64()?; let off = a.u64()?; let inst = a.u64()?; let bv = a.u64()? as i64; let bi = a.u64()?;
                    let pt: metal::PrimitiveType = me(prim, "primitive")?;
                    render.as_mut().ok_or("no render encoder")?.draw_indexed_primitives(pt, count as u32, me(it, "index type")?, self.buffer(ib)?, off, inst.max(1) as u32, bv as i32, bi as u32).map_err(e)?;
                }
                C_COPY_BUF_TEX => {
                    let b = a.u64()?; let off = a.u64()?; let bpr = a.u64()?; let bpi = a.u64()?; let sz = size3(&mut a)?;
                    let t = a.u64()?; let slice = a.u64()?; let level = a.u64()?; let o = Origin::new(a.u64()?, a.u64()?, a.u64()?);
                    blit.as_mut().ok_or("no blit encoder")?.copy_from_buffer_to_texture(self.buffer(b)?, off, bpr, bpi, sz, self.texture(t)?, slice, level, o, BlitOption::None).map_err(e)?;
                }
                C_COPY_TEX_BUF => {
                    let t = a.u64()?; let slice = a.u64()?; let level = a.u64()?; let o = Origin::new(a.u64()?, a.u64()?, a.u64()?); let sz = size3(&mut a)?;
                    let b = a.u64()?; let off = a.u64()?; let bpr = a.u64()?; let bpi = a.u64()?;
                    blit.as_mut().ok_or("no blit encoder")?.copy_from_texture_to_buffer(self.texture(t)?, slice, level, o, sz, self.buffer(b)?, off, bpr, bpi, BlitOption::None).map_err(e)?;
                }
                C_SET_COMPUTE_PSO => {
                    let h = a.u64()?;
                    let pso = match self.objs.get(&h) { Some(Obj::ComputePso(p)) => p, _ => return Err(format!("{h} is not a compute pipeline")) };
                    compute.as_mut().ok_or("no compute encoder")?.set_compute_pipeline_state(pso).map_err(e)?;
                }
                C_SET_BUFFER => {
                    let stage = a.u32()?; let index = a.u32()?; let h = a.u64()?; let off = a.u64()?;
                    let b = if h == 0 { None } else { Some(self.buffer(h)?) };
                    match stage {
                        0 => { compute.as_mut().ok_or("no compute encoder")?.set_buffer(b, off, index).map_err(e)?; }
                        1 => { render.as_mut().ok_or("no render encoder")?.set_vertex_buffer(b, off, index).map_err(e)?; }
                        _ => { render.as_mut().ok_or("no render encoder")?.set_fragment_buffer(b, off, index).map_err(e)?; }
                    }
                }
                C_SET_BYTES => {
                    let stage = a.u32()?; let index = a.u32()?;
                    match stage {
                        0 => { compute.as_mut().ok_or("no compute encoder")?.set_bytes(a.rest(), index).map_err(e)?; }
                        1 => { render.as_mut().ok_or("no render encoder")?.set_vertex_bytes(a.rest(), index).map_err(e)?; }
                        _ => { render.as_mut().ok_or("no render encoder")?.set_fragment_bytes(a.rest(), index).map_err(e)?; }
                    }
                }
                C_SET_VFT => {
                    let stage = a.u32()?; let index = a.u32()?; let h = a.u64()?;
                    let t = if h == 0 { None } else { match self.objs.get(&h) { Some(Obj::FnTable(t)) => Some(t), _ => return Err(format!("{h} is not a function table")) } };
                    match stage {
                        0 => { compute.as_mut().ok_or("no compute encoder")?.set_visible_function_table(t, index).map_err(e)?; }
                        1 => { render.as_mut().ok_or("no render encoder")?.set_vertex_visible_function_table(t, index).map_err(e)?; }
                        _ => { render.as_mut().ok_or("no render encoder")?.set_fragment_visible_function_table(t, index).map_err(e)?; }
                    }
                }
                C_SET_TG_MEMORY => {
                    let index = a.u32()?; let len = a.u32()?;
                    compute.as_mut().ok_or("no compute encoder")?.set_threadgroup_memory_length(len, index).map_err(e)?;
                }
                C_DISPATCH_THREADS => {
                    let g = size3(&mut a)?; let t = size3(&mut a)?;
                    compute.as_mut().ok_or("no compute encoder")?.dispatch_threads(g, t).map_err(e)?;
                }
                C_DISPATCH_TGROUPS => {
                    let g = size3(&mut a)?; let t = size3(&mut a)?;
                    compute.as_mut().ok_or("no compute encoder")?.dispatch_threadgroups(g, t).map_err(e)?;
                }
                C_COPY_BUF => {
                    let s = a.u64()?; let so = a.u64()?; let d = a.u64()?; let dof = a.u64()?; let n = a.u64()?;
                    blit.as_mut().ok_or("no blit encoder")?.copy_from_buffer_to_buffer(self.buffer(s)?, so, self.buffer(d)?, dof, n).map_err(e)?;
                }
                C_FILL_BUF => {
                    let b = a.u64()?; let off = a.u64()?; let n = a.u64()?; let v = a.u32()? as u8;
                    blit.as_mut().ok_or("no blit encoder")?.fill_buffer(self.buffer(b)?, off..off + n, v).map_err(e)?;
                }
                other => return Err(format!("command {other} not implemented")),
            }
        }
        Ok(())
    }
}

/// The answer of a WAIT: the status of the command buffer when it is done (MTLCommandBufferStatus: 4 completed, 5 error).
fn wait_answer(cb: &CommandBuffer) -> Vec<u8> {
    let _ = cb.wait_until_completed_for(Duration::from_secs(60));
    let st = cb.status();
    let code: u32 = match st { CommandBufferStatus::Completed => 4, CommandBufferStatus::Error => 5, _ => 3 };
    let mut out = code.to_le_bytes().to_vec();
    if code != 4 { out.extend(format!("{st:?} {:?}", cb.error()).as_bytes()); }
    out
}

fn reply(w: &Mutex<UnixStream>, status: u32, seq: &[u8], ans: &[u8]) -> io::Result<()> {
    let mut rep = Vec::with_capacity(16 + ans.len());
    rep.extend(status.to_le_bytes());
    rep.extend((ans.len() as u32).to_le_bytes());
    rep.extend(seq);
    rep.extend(ans);
    w.lock().unwrap().write_all(&rep)
}

fn serve(mut s: UnixStream) -> io::Result<()> {
    let mut sess = Session { objs: HashMap::new(), queues: HashMap::new(), subs: HashMap::new(), next: 0, inflight: Vec::new(), released: Vec::new() };
    let w = Arc::new(Mutex::new(s.try_clone()?));
    loop {
        let mut h = [0u8; 16];
        if s.read_exact(&mut h).is_err() { return Ok(()); }
        let op = u32::from_le_bytes(h[0..4].try_into().unwrap());
        let len = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
        let seq = &h[8..16];
        let mut body = vec![0u8; len];
        s.read_exact(&mut body)?;
        if op == WAIT {		/* answered when the GPU is done, by a thread of its own: the next requests go on */
            let sid = if body.len() >= 8 { u64::from_le_bytes(body[0..8].try_into().unwrap()) } else { 0 };
            let seq = seq.to_vec();
            match sess.subs.remove(&sid) {
                Some(cb) => { let w = w.clone(); std::thread::spawn(move || { let a = wait_answer(&cb); let _ = reply(&w, 0, &seq, &a); }); }
                None => reply(&w, 1, &seq, format!("no submission {sid}").as_bytes())?,
            }
            continue;
        }
        let (status, ans) = match sess.handle(op, &body) {
            Ok(a) => (0u32, a),
            Err(t) => { eprintln!("pear-metal-helper: request {op}: {t}"); (1u32, t.into_bytes()) }
        };
        reply(&w, status, seq, &ans)?;
    }
}

/// `--probe FILE...`: load each metallib as a program would, make every function and a compute pipeline for every kernel;
/// prints one line per file and the first errors (for measuring the metallibs that Mac programs and frameworks ship).
fn probe(files: &[String]) -> io::Result<()> {
    let dev = device().map_err(io::Error::other)?;
    for file in files {
        let bytes = std::fs::read(file)?;
        let lib = match dev.new_library_with_data(&bytes) {
            Ok(l) => l,
            Err(e) => { println!("LIB-FAIL {file}: {}", format!("{e:?}").chars().take(220).collect::<String>()); continue; }
        };
        let names = lib.function_names();
        let (mut fok, mut kok, mut kern, mut errs) = (0, 0, 0, Vec::new());
        for name in &names {
            match lib.new_function_with_name(name) {
                Ok(f) => {
                    fok += 1;
                    if matches!(f.function_type().map(|t| format!("{t:?}")).as_deref(), Ok("Kernel")) {
                        kern += 1;
                        match dev.new_compute_pipeline_state_with_function(&f, &PipelineOptions::default()) {
                            Ok(_) => kok += 1,
                            Err(e) => errs.push(format!("pso {name}: {}", format!("{e:?}").chars().take(200).collect::<String>())),
                        }
                    }
                }
                Err(e) => errs.push(format!("fn {name}: {}", format!("{e:?}").chars().take(200).collect::<String>())),
            }
        }
        println!("LIB {file}: {} functions, {fok} made, kernels {kok}/{kern} pipelines", names.len());
        if std::env::var_os("PROBE_NAMES").is_some() { for n in &names { println!("    fn {n}"); } }
        for e in errs.iter().take(3) { println!("    {e}"); }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--probe") { return probe(&args[2..]); }
    let path = std::env::args().nth(1).unwrap_or_else(|| "/var/run/pear-metal.sock".into());
    let _ = std::fs::remove_file(&path);
    let l = UnixListener::bind(&path)?;
    // SAFETY: chmod of the socket we just made, so that every user's programs can reach it.
    unsafe { libc::chmod(CString::new(path.clone()).unwrap().as_ptr(), 0o666) };
    eprintln!("pear-metal-helper: listening on {path}");
    for c in l.incoming() {
        match c {
            Ok(s) => { std::thread::spawn(move || { let _ = serve(s); }); }
            Err(e) => eprintln!("pear-metal-helper: accept: {e}"),
        }
    }
    Ok(())
}
