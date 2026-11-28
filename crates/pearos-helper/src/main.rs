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

use metal2vulkan_runtime::{
    Buffer, CommandBuffer, CommandBufferStatus, CommandQueue, ComputePipelineState, Device, Function,
    HostMemory, Library, PipelineOptions, ResourceOptions, Size,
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
const BUFFER_NEW: u32 = 10;
const LIBRARY_NEW: u32 = 20;
const FUNCTION_NEW: u32 = 21;
const COMPUTE_PSO_NEW: u32 = 30;
const COMMIT: u32 = 40;
const WAIT: u32 = 41;

const C_COMPUTE_BEGIN: u16 = 1;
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

enum Obj {
    Buffer(Buffer, #[allow(dead_code)] Option<Mapping>),
    Library(Library),
    Function(Function),
    ComputePso(ComputePipelineState),
}

struct Session {
    objs: HashMap<u64, Obj>,
    queues: HashMap<u64, CommandQueue>,
    subs: HashMap<u64, CommandBuffer>,
    next: u64,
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
    fn cstr(&mut self) -> Res<String> {
        let rest = &self.b[self.p..];
        let n = rest.iter().position(|&c| c == 0).ok_or("a string without NUL")?;
        let s = String::from_utf8_lossy(&rest[..n]).into_owned();
        self.p += n + 1;
        Ok(s)
    }
    fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.p..];
        self.p = self.b.len();
        s
    }
}

fn size3(r: &mut Rd) -> Res<Size> { Ok(Size::new(r.u64()?, r.u64()?, r.u64()?)) }

impl Session {
    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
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
            RELEASE => {
                let h = r.u64()?;
                self.objs.remove(&h);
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
            LIBRARY_NEW => {
                let lib = dev.new_library_with_data(r.rest()).map_err(|e| format!("new_library_with_data: {e:?}"))?;
                let names = lib.function_names();
                let h = self.id();
                out.extend(h.to_le_bytes());
                for n in names { out.extend(n.as_bytes()); out.push(0); }
                self.objs.insert(h, Obj::Library(lib));
            }
            FUNCTION_NEW => {
                let lh = r.u64()?;
                let name = r.cstr()?;
                let lib = match self.objs.get(&lh) { Some(Obj::Library(l)) => l, _ => return Err(format!("{lh} is not a library")) };
                let f = lib.new_function_with_name(&name).map_err(|e| format!("new_function_with_name {name}: {e:?}"))?;
                let t = match f.function_type().map(|t| format!("{t:?}")).unwrap_or_default().as_str() { "Vertex" => 1u32, "Fragment" => 2, "Kernel" => 3, _ => 0 };
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(t.to_le_bytes());
                self.objs.insert(h, Obj::Function(f));
            }
            COMPUTE_PSO_NEW => {
                let fh = r.u64()?;
                let f = match self.objs.get(&fh) { Some(Obj::Function(f)) => f, _ => return Err(format!("{fh} is not a function")) };
                let pso = dev.new_compute_pipeline_state_with_function(f, &PipelineOptions::default()).map_err(|e| format!("compute pipeline: {e:?}"))?;
                let h = self.id();
                out.extend(h.to_le_bytes());
                out.extend(pso.max_total_threads_per_threadgroup().to_le_bytes());
                out.extend(pso.thread_execution_width().to_le_bytes());
                out.extend(pso.static_threadgroup_memory_length().to_le_bytes());
                self.objs.insert(h, Obj::ComputePso(pso));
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
                C_END => {
                    if let Some(mut c) = compute.take() { c.end_encoding().map_err(e)?; }
                    if let Some(mut b) = blit.take() { b.end_encoding().map_err(e)?; }
                }
                C_SET_COMPUTE_PSO => {
                    let h = a.u64()?;
                    let pso = match self.objs.get(&h) { Some(Obj::ComputePso(p)) => p, _ => return Err(format!("{h} is not a compute pipeline")) };
                    compute.as_mut().ok_or("no compute encoder")?.set_compute_pipeline_state(pso).map_err(e)?;
                }
                C_SET_BUFFER => {
                    let _stage = a.u32()?; let index = a.u32()?; let h = a.u64()?; let off = a.u64()?;
                    let b = if h == 0 { None } else { Some(self.buffer(h)?) };
                    compute.as_mut().ok_or("no compute encoder")?.set_buffer(b, off, index).map_err(e)?;
                }
                C_SET_BYTES => {
                    let _stage = a.u32()?; let index = a.u32()?;
                    compute.as_mut().ok_or("no compute encoder")?.set_bytes(a.rest(), index).map_err(e)?;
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
    let mut sess = Session { objs: HashMap::new(), queues: HashMap::new(), subs: HashMap::new(), next: 0 };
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

fn main() -> io::Result<()> {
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
