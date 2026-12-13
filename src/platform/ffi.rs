//! Unsafe calls into libc, kept in one module with their safe wrappers. std
//! links libc, so these symbols resolve without a `#[link]` attribute; we
//! declare only the handful we need.
//!
//! Five jobs live here:
//!   1. mapping the keyboard keymap fd the compositor sends: `mmap`/`munmap`.
//!   2. fd-passing on the Wayland socket: `sendmsg`/`recvmsg` with SCM_RIGHTS
//!      ancillary data, which is how the compositor hands us the keyboard
//!      keymap fd (and how we pass dmabuf and syncobj fds back).
//!   3. runtime library loading (`dlopen`/`dlsym`) for the Vulkan loader, so a
//!      machine without Vulkan reports a clean error instead of failing to link
//!      (a `#[link]` would make the loader a hard startup dependency).
//!   4. the dma-buf sync-file ioctls, the implicit-sync bridge between the
//!      GPU backend's explicit fences and the fences other dmabuf users (the
//!      compositor) observe. Kernel dma-buf core, driver-independent.
//!   5. local wall-clock time (`localtime_r`), for the timestamp a pasted image's
//!      filename carries: the zone rules are the system's, not ours to model.
//!
//! Struct layouts (`msghdr`, `iovec`, `cmsghdr`) mirror the Linux x86_64/arm64
//! ABI; this targets Linux/Wayland and nothing else.

use core::ffi::{CStr, c_char, c_int, c_long, c_short, c_uint, c_ulong, c_void};
use std::ffi::CString;
use std::mem;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::platform::error::{Error, Result};

// ---------------------------------------------------------------------------
// Constants (Linux generic ABI).
// ---------------------------------------------------------------------------

const PROT_READ: c_int = 0x1;
const MAP_PRIVATE: c_int = 0x2;

/// `lseek` whence: from the end of the file, i.e. seek(0) yields its size.
const SEEK_END: c_int = 2;

const SOL_SOCKET: c_int = 1;
const SCM_RIGHTS: c_int = 1;
const MSG_NOSIGNAL: c_int = 0x4000;
/// Send without waiting for room.
const MSG_DONTWAIT: c_int = 0x40;
const MSG_CMSG_CLOEXEC: c_int = 0x4000_0000;
/// Set in `msg_flags` by `recvmsg` when the control buffer was too small to hold
/// all the ancillary data, so some passed fds were dropped.
const MSG_CTRUNC: c_int = 0x8;

/// Open the pipe with both ends close-on-exec.
const O_CLOEXEC: c_int = 0x8_0000;
/// Open without waiting: a read of an empty pipe returns rather than waiting (the
/// wake pipe, drained after poll reports it readable), and a FIFO opens without
/// waiting for a writer.
pub(crate) const O_NONBLOCK: c_int = 0x800;

const EINTR: c_int = 4;
/// A timed-out or would-block read (EAGAIN == EWOULDBLOCK on Linux).
const EAGAIN: c_int = 11;

/// Resolve all symbols at load time, so a broken library fails at `dlopen`
/// rather than at first call.
const RTLD_NOW: c_int = 2;

/// The ioctl or its flags are not supported (pre-6.0 kernel, or an exporter
/// without sync-file support); the sync bridge then degrades to CPU waits.
const ENOTTY: c_int = 25;
const EINVAL: c_int = 22;
/// A wait whose timeout passed first.
const ETIME: c_int = 62;
/// The C library has the call but the kernel does not.
const ENOSYS: c_int = 38;
/// No such process.
const ESRCH: c_int = 3;

const SIGKILL: c_int = 9;
/// waitid: wait for the one process named by id.
const P_PID: c_int = 1;
/// waitid: report a process that has exited.
const WEXITED: c_int = 4;
/// waitid: leave the process waitable, so it is not reaped.
const WNOWAIT: c_int = 0x0100_0000;

/// Resolve a path argument against the working directory, the way rename does.
const AT_FDCWD: c_int = -100;
/// renameat2: fail with EEXIST when something is at the new path.
const RENAME_NOREPLACE: c_uint = 1;

/// `struct dma_buf_export_sync_file` / `struct dma_buf_import_sync_file`:
/// identical layout, flags plus a sync-file fd (out for export, in for import).
#[repr(C)]
struct DmaBufSyncFile {
    flags: u32,
    fd: c_int,
}

/// `DMA_BUF_SYNC_WRITE`: for export, "every fence a writer must wait on"
/// (readers and writers); for import, "this fence is a write" (readers and
/// writers must wait on it). The GPU backend is always the writer, so this is
/// the only flag it uses.
const DMA_BUF_SYNC_WRITE: u32 = 2;

/// `_IOWR('b', 2, struct dma_buf_export_sync_file)`.
const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: c_ulong = 0xc008_6202;
/// `_IOW('b', 3, struct dma_buf_import_sync_file)`.
const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: c_ulong = 0x4008_6203;

// ---------------------------------------------------------------------------
// C struct layouts.
// ---------------------------------------------------------------------------

#[repr(C)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

#[repr(C)]
struct MsgHdr {
    msg_name: *mut c_void,
    msg_namelen: c_uint,
    // repr(C) inserts 4 bytes of padding here to 8-align the pointer below,
    // matching the C layout.
    msg_iov: *mut IoVec,
    msg_iovlen: usize,
    msg_control: *mut c_void,
    msg_controllen: usize,
    msg_flags: c_int,
}

#[repr(C)]
struct CmsgHdr {
    cmsg_len: usize,
    cmsg_level: c_int,
    cmsg_type: c_int,
}

// ---------------------------------------------------------------------------
// FFI declarations.
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn sendmsg(sockfd: c_int, msg: *const MsgHdr, flags: c_int) -> isize;
    fn recvmsg(sockfd: c_int, msg: *mut MsgHdr, flags: c_int) -> isize;
    fn pipe2(pipefd: *mut c_int, flags: c_int) -> c_int;
    #[link_name = "eventfd"]
    fn eventfd_raw(initval: c_uint, flags: c_int) -> c_int;
    fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn __errno_location() -> *mut c_int;
    // In libc proper since glibc 2.34 (earlier glibc kept them in libdl, which
    // this dependency-free build does not link; the target systems are newer).
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn localtime_r(time: *const i64, result: *mut Tm) -> *mut Tm;
    fn gettid() -> c_int;
    #[link_name = "kill"]
    fn kill_raw(pid: c_int, sig: c_int) -> c_int;
    fn waitid(idtype: c_int, id: c_uint, infop: *mut c_void, options: c_int) -> c_int;
    fn renameat2(
        olddirfd: c_int,
        oldpath: *const c_char,
        newdirfd: c_int,
        newpath: *const c_char,
        flags: c_uint,
    ) -> c_int;
}

/// The kernel's id for the calling thread: unique among the threads alive on the
/// system, and equal to the process id on the main thread.
pub fn thread_id() -> i32 {
    // SAFETY: gettid takes nothing and cannot fail.
    unsafe { gettid() }
}

/// `struct tm`, the Linux/glibc layout. Only the civil fields below are read; the
/// rest are here to size the struct correctly, since `localtime_r` writes all of it.
#[repr(C)]
struct Tm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: *const c_char,
}

/// A wall-clock date and time, broken into the parts a person reads. Fields are as
/// written rather than as C stores them: a full year, and months and days from 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    /// 1..=12.
    pub month: u32,
    /// 1..=31.
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

/// The local wall-clock time for a unix timestamp: the zone and its daylight rules
/// come from the system (`TZ`, else `/etc/localtime`), which is what makes a
/// timestamp written into a filename read as the time the user was at.
///
/// `None` when the conversion fails, which for a plausible timestamp it does not.
pub fn local_time(unix_seconds: i64) -> Option<LocalTime> {
    let mut tm = mem::MaybeUninit::<Tm>::uninit();
    // SAFETY: `localtime_r` fills the caller's `struct tm` and returns it, or null
    // on failure; the timestamp is passed by pointer and only read. On success the
    // struct is initialized, so reading it is defined.
    let tm = unsafe {
        if localtime_r(&unix_seconds, tm.as_mut_ptr()).is_null() {
            return None;
        }
        tm.assume_init()
    };
    Some(LocalTime {
        // C counts years from 1900 and months from 0; a reader does not.
        year: tm.tm_year.checked_add(1900)?,
        month: u32::try_from(tm.tm_mon.checked_add(1)?).ok()?,
        day: u32::try_from(tm.tm_mday).ok()?,
        hour: u32::try_from(tm.tm_hour).ok()?,
        minute: u32::try_from(tm.tm_min).ok()?,
        second: u32::try_from(tm.tm_sec).ok()?,
    })
}

fn errno() -> c_int {
    // SAFETY: glibc/musl both expose a valid thread-local errno here.
    unsafe { *__errno_location() }
}

/// `Ok(())` when the syscall return `rc` is zero, else an error naming `what`
/// with the current errno. The shared success-or-errno tail of the ioctl
/// wrappers below (the FFI analog of vulkan's `check`).
fn ok_or_errno(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::msg(format!("{what} failed: errno {}", errno())))
    }
}

// ---------------------------------------------------------------------------
// Waiting on several fds at once (the compositor socket + the inotify fd).
// ---------------------------------------------------------------------------

// Data to read, plus the error and hang-up conditions. The latter two also make
// a following read return at once (with the error or EOF), so the caller treats
// them as "ready, go find out" rather than a reason to keep waiting.
const POLLIN: c_short = 0x0001;
const POLLOUT: c_short = 0x0004;
const POLLERR: c_short = 0x0008;
const POLLHUP: c_short = 0x0010;

#[repr(C)]
#[derive(Clone, Copy)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

/// A set of descriptors to wait on together. The event loop rebuilds it each pass
/// (clear keeps the capacity, so an idle wait allocates nothing) and asks afterwards
/// which slots woke it.
#[derive(Default)]
pub struct PollSet {
    fds: Vec<PollFd>,
}

impl PollSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every registered descriptor, keeping the capacity.
    pub fn clear(&mut self) {
        self.fds.clear();
    }

    /// Register fd for reading, returning the slot readable answers for.
    pub fn add(&mut self, fd: RawFd) -> usize {
        self.push(fd, POLLIN)
    }

    /// Register fd for reading and for room to write, returning the slot readable
    /// and writable answer for.
    pub fn add_writable(&mut self, fd: RawFd) -> usize {
        self.push(fd, POLLIN | POLLOUT)
    }

    fn push(&mut self, fd: RawFd, events: c_short) -> usize {
        self.fds.push(PollFd {
            fd,
            events,
            revents: 0,
        });
        self.fds.len() - 1
    }

    /// Block until a registered descriptor is ready or timeout passes; None, or a
    /// timeout past what the clock can hold, waits indefinitely. A signal resumes the
    /// wait for what is left of the timeout.
    pub fn wait(&mut self, timeout: Option<Duration>) -> Result<()> {
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        for slot in &mut self.fds {
            slot.revents = 0;
        }
        loop {
            let ms = match deadline {
                None => -1,
                Some(deadline) => poll_ms(deadline.saturating_duration_since(Instant::now())),
            };
            // SAFETY: fds holds len initialized entries and is exclusively borrowed
            // for the call, which writes only their revents.
            let n = unsafe { poll(self.fds.as_mut_ptr(), self.fds.len() as c_ulong, ms) };
            if n >= 0 {
                return Ok(());
            }
            if errno() != EINTR {
                return Err(Error::msg(format!("poll failed: errno {}", errno())));
            }
        }
    }

    /// Whether slot woke the last wait with something to read. Hang-up and error
    /// count: the read that follows reports them.
    pub fn readable(&self, slot: usize) -> bool {
        self.fds
            .get(slot)
            .is_some_and(|p| p.revents & (POLLIN | POLLHUP | POLLERR) != 0)
    }

    /// Whether slot, registered with add_writable, woke the last wait with room.
    pub fn writable(&self, slot: usize) -> bool {
        self.fds.get(slot).is_some_and(|p| p.revents & POLLOUT != 0)
    }
}

/// A poll timeout in milliseconds, rounded up so the wait never ends early, and
/// clamped so a very long duration cannot wrap the c_int.
fn poll_ms(timeout: Duration) -> c_int {
    timeout
        .as_nanos()
        .div_ceil(1_000_000)
        .min(c_int::MAX as u128) as c_int
}

// ---------------------------------------------------------------------------
// Renaming without replacing.
// ---------------------------------------------------------------------------

/// Rename from to to, failing with AlreadyExists when something is already at to.
/// A plain rename replaces a file there, and an empty directory when from is one.
///
/// A filesystem or kernel without the no-replace flag answers EINVAL or ENOSYS;
/// there the rename runs plainly after checking that the new name is free, which
/// leaves a window between the check and the rename.
#[allow(
    clippy::disallowed_methods,
    reason = "the primitive itself, which only a lane may call"
)]
pub fn rename_no_replace(from: &Path, to: &Path) -> std::io::Result<()> {
    let old = CString::new(from.as_os_str().as_bytes())?;
    let new = CString::new(to.as_os_str().as_bytes())?;
    // SAFETY: both pointers are NUL-terminated strings that outlive the call.
    let rc = unsafe {
        renameat2(
            AT_FDCWD,
            old.as_ptr(),
            AT_FDCWD,
            new.as_ptr(),
            RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if !matches!(err.raw_os_error(), Some(EINVAL | ENOSYS)) {
        return Err(err);
    }
    if std::fs::symlink_metadata(to).is_ok() {
        return Err(std::io::ErrorKind::AlreadyExists.into());
    }
    std::fs::rename(from, to)
}

// ---------------------------------------------------------------------------
// Memory mapping (the keyboard keymap fd).
// ---------------------------------------------------------------------------

/// Read `len` bytes a compositor sent over an fd (the keyboard keymap, the dmabuf
/// format table) into an owned `Vec`: map the fd read-only, copy the bytes out,
/// and release the mapping. The one region of `unsafe` needed to read a raw
/// mapping lives here, so callers deal only in `Vec<u8>`; `len` must be non-zero
/// (`mmap` rejects a zero length). Errors if the mapping fails.
///
/// `len` is always the *sender's* claim about a file we did not create, and mmap
/// will happily map past the end of a short one: the mapping succeeds, and the
/// first read of a page beyond the file's last raises SIGBUS, which no `Result`
/// can catch and no compositor is obliged to spare us. So the claim is measured
/// against the file before a byte of it is mapped.
pub fn read_mapped(fd: RawFd, len: usize) -> Result<Vec<u8>> {
    let size = file_size(fd)?;
    if len as u64 > size {
        return Err(Error::msg(format!(
            "sender claimed {len} bytes over an fd holding {size}"
        )));
    }
    let ptr = mmap_ro(fd, len)?;
    // SAFETY: mmap_ro returned a live mapping of `len` readable bytes; the slice
    // is copied into an owned Vec and the mapping is released before returning, so
    // the raw pointer never escapes this function.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec();
    // SAFETY: ptr/len came from mmap_ro just above and are not used again.
    unsafe { unmap(ptr, len) };
    Ok(bytes)
}

/// The size of the file behind `fd`, via a seek to its end. The fds this layer is
/// handed (memfds, shm segments) are seekable, and the offset is not used again:
/// [`mmap_ro`] maps from an explicit offset of 0.
fn file_size(fd: RawFd) -> Result<u64> {
    // SAFETY: `fd` is a live descriptor owned by the caller for this call; lseek
    // touches no memory.
    let end = unsafe { lseek(fd, 0, SEEK_END) };
    if end < 0 {
        return Err(Error::msg(format!("lseek failed: errno {}", errno())));
    }
    Ok(end as u64)
}

/// Map `len` bytes of `fd` private and read-only.
fn mmap_ro(fd: RawFd, len: usize) -> Result<*mut u8> {
    // SAFETY: a fresh anonymous read-only private mapping of a received fd is
    // sound; failure is checked below.
    let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
    if p as isize == -1 {
        return Err(Error::msg(format!("mmap (ro) failed: errno {}", errno())));
    }
    Ok(p as *mut u8)
}

/// Unmap a mapping previously returned by [`mmap_ro`].
///
/// # Safety
/// `ptr`/`len` must come from a live mapping that is not used again afterwards.
unsafe fn unmap(ptr: *mut u8, len: usize) {
    // SAFETY: forwarded contract from the caller.
    unsafe {
        munmap(ptr as *mut c_void, len);
    }
}

// ---------------------------------------------------------------------------
// SCM_RIGHTS ancillary-data plumbing.
// ---------------------------------------------------------------------------

const CMSG_CAP: usize = 256;

/// A control-message buffer, over-aligned so a `cmsghdr` can be written at its
/// start. 256 bytes holds well over a dozen fds, far more than we ever pass.
#[repr(C, align(8))]
struct CmsgBuf([u8; CMSG_CAP]);

impl CmsgBuf {
    fn zeroed() -> Self {
        CmsgBuf([0; CMSG_CAP])
    }
}

const fn cmsg_align(len: usize) -> usize {
    let a = mem::size_of::<usize>();
    (len + a - 1) & !(a - 1)
}

const fn cmsg_space(data_len: usize) -> usize {
    cmsg_align(mem::size_of::<CmsgHdr>()) + cmsg_align(data_len)
}

const fn cmsg_len(data_len: usize) -> usize {
    cmsg_align(mem::size_of::<CmsgHdr>()) + data_len
}

/// Send as much of bytes on sock as it takes without waiting, attaching fds as
/// SCM_RIGHTS ancillary data to the first byte: the count sent, or None when the
/// socket has no room. Wayland always pairs an fd with the (non-empty) request
/// that references it, so fds with no bytes would be dropped.
pub fn send_some(sock: RawFd, bytes: &[u8], fds: &[RawFd]) -> Result<Option<usize>> {
    debug_assert!(
        fds.is_empty() || !bytes.is_empty(),
        "send_some called with fds but no bytes; the fds would be dropped"
    );
    let data_len = mem::size_of_val(fds);
    if cmsg_space(data_len) > CMSG_CAP {
        return Err(Error::msg("too many fds for one control message"));
    }
    let iov = IoVec {
        iov_base: bytes.as_ptr() as *mut c_void,
        iov_len: bytes.len(),
    };
    let mut cbuf = CmsgBuf::zeroed();
    let (control, controllen) = if fds.is_empty() {
        (core::ptr::null_mut(), 0)
    } else {
        let hdr = CmsgHdr {
            cmsg_len: cmsg_len(data_len),
            cmsg_level: SOL_SOCKET,
            cmsg_type: SCM_RIGHTS,
        };
        // SAFETY: cbuf is 8-aligned and large enough (checked above); the header
        // and then each fd are written into it.
        unsafe {
            core::ptr::write(cbuf.0.as_mut_ptr() as *mut CmsgHdr, hdr);
            let data = cbuf
                .0
                .as_mut_ptr()
                .add(cmsg_align(mem::size_of::<CmsgHdr>()));
            for (i, &fd) in fds.iter().enumerate() {
                core::ptr::write_unaligned(data.add(i * mem::size_of::<RawFd>()) as *mut RawFd, fd);
            }
        }
        (cbuf.0.as_mut_ptr() as *mut c_void, cmsg_space(data_len))
    };
    let msg = MsgHdr {
        msg_name: core::ptr::null_mut(),
        msg_namelen: 0,
        msg_iov: &iov as *const IoVec as *mut IoVec,
        msg_iovlen: 1,
        msg_control: control,
        msg_controllen: controllen,
        msg_flags: 0,
    };
    loop {
        // SAFETY: msg points at a fully initialized header whose iov and control
        // buffers outlive the call.
        let n = unsafe { sendmsg(sock, &msg, MSG_NOSIGNAL | MSG_DONTWAIT) };
        if n >= 0 {
            return Ok(Some(n as usize));
        }
        match errno() {
            EINTR => continue,
            EAGAIN => return Ok(None),
            e => return Err(Error::msg(format!("sendmsg failed: errno {e}"))),
        }
    }
}

/// Receive into `buf`, appending any fds carried as SCM_RIGHTS ancillary data
/// to `out`. Returns `Some(n)` data bytes (0 means the peer closed), or `None`
/// if the socket's read timeout elapsed with no data (EAGAIN), which the caller
/// uses to drive key-repeat timing.
pub fn recv_with_fds(sock: RawFd, buf: &mut [u8], out: &mut Vec<OwnedFd>) -> Result<Option<usize>> {
    loop {
        let iov = IoVec {
            iov_base: buf.as_mut_ptr() as *mut c_void,
            iov_len: buf.len(),
        };
        let mut cbuf = CmsgBuf::zeroed();
        let mut msg = MsgHdr {
            msg_name: core::ptr::null_mut(),
            msg_namelen: 0,
            msg_iov: &iov as *const IoVec as *mut IoVec,
            msg_iovlen: 1,
            msg_control: cbuf.0.as_mut_ptr() as *mut c_void,
            msg_controllen: CMSG_CAP,
            msg_flags: 0,
        };

        // SAFETY: msg points at an initialized header with live iov/control
        // buffers; recvmsg fills them and updates msg_controllen.
        let n = unsafe { recvmsg(sock, &mut msg, MSG_CMSG_CLOEXEC) };
        if n < 0 {
            let e = errno();
            if e == EINTR {
                continue;
            }
            if e == EAGAIN {
                return Ok(None);
            }
            return Err(Error::msg(format!("recvmsg failed: errno {e}")));
        }
        // A full control buffer means the kernel truncated the ancillary data and
        // some passed fds were lost. CMSG_CAP holds far more than Wayland's 1-2
        // fds, so this is unreachable; surface it rather than proceed with a
        // half-received message if it ever fires.
        if msg.msg_flags & MSG_CTRUNC != 0 {
            return Err(Error::msg(
                "recvmsg truncated ancillary data (too many fds)",
            ));
        }
        parse_cmsgs(&cbuf, msg.msg_controllen, out);
        return Ok(Some(n as usize));
    }
}

/// Create a close-on-exec pipe, returning `(read_end, write_end)`. Used to
/// transfer clipboard data to and from the compositor.
pub fn pipe() -> Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0 as c_int; 2];
    // SAFETY: fds is a live 2-element array the call fills in.
    let rc = unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) };
    if rc < 0 {
        return Err(Error::msg(format!("pipe2 failed: errno {}", errno())));
    }
    // SAFETY: both fds are fresh and owned.
    let read_end = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_end = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_end, write_end))
}

/// Create a close-on-exec, non-blocking eventfd: a counter another thread bumps with
/// event_signal to make a poll on it fire, which is how a worker wakes an event loop
/// parked in PollSet::wait.
pub fn eventfd() -> Result<OwnedFd> {
    // SAFETY: the call takes no pointers; a negative return is checked below.
    let fd = unsafe { eventfd_raw(0, O_CLOEXEC | O_NONBLOCK) };
    if fd < 0 {
        return Err(Error::msg(format!("eventfd failed: errno {}", errno())));
    }
    // SAFETY: the fd is fresh and owned.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Send SIGKILL to every process in group pgid. A group already gone is not an
/// error. The id names the caller's child's group only while that child, its
/// leader, is unreaped, which the caller ensures.
pub fn kill_group(pgid: u32) -> Result<()> {
    let target = group_target(pgid)?;
    // SAFETY: kill takes two ints; the target names one process group.
    if unsafe { kill_raw(target, SIGKILL) } < 0 && errno() != ESRCH {
        return Err(Error::msg(format!("kill failed: errno {}", errno())));
    }
    Ok(())
}

/// What kill takes to signal process group pgid and nothing else. Ids 0 and 1 are
/// refused: to kill they mean the caller's own group and every process the user
/// may signal.
fn group_target(pgid: u32) -> Result<c_int> {
    match c_int::try_from(pgid) {
        Ok(id) if id > 1 => Ok(-id),
        _ => Err(Error::msg(format!(
            "{pgid} does not name a child's process group"
        ))),
    }
}

/// Wait until child process pid has exited, without reaping it: it stays a zombie
/// whose id no other process can take until the caller reaps it.
pub fn wait_exited(pid: u32) -> Result<()> {
    // siginfo_t is 128 bytes on Linux; nothing in it is read.
    let mut info = [0u64; 16];
    loop {
        // SAFETY: info is a live, writable buffer the size of siginfo_t.
        let rc = unsafe {
            waitid(
                P_PID,
                pid,
                info.as_mut_ptr().cast::<c_void>(),
                WEXITED | WNOWAIT,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        match errno() {
            EINTR => continue,
            e => return Err(Error::msg(format!("waitid failed: errno {e}"))),
        }
    }
}

/// Bump an eventfd's counter, waking whoever polls it. Safe from any thread. A full
/// counter (2^64 signals with no reader) is the only failure, and nothing useful
/// follows from it.
pub fn event_signal(fd: RawFd) {
    let one: u64 = 1;
    // SAFETY: an 8-byte write of a live local, the width an eventfd takes.
    unsafe {
        let _ = write(fd, (&one as *const u64).cast::<c_void>(), 8);
    }
}

/// Reset an eventfd's counter, so a poll on it does not fire again for signals
/// already serviced. An already-zero counter answers EAGAIN, which is not an error.
pub fn event_drain(fd: RawFd) {
    let mut count = 0u64;
    // SAFETY: an 8-byte read into a live local, the eventfd's own width.
    unsafe {
        let _ = read(fd, (&mut count as *mut u64).cast::<c_void>(), 8);
    }
}

/// One read of fd into buf, restarted when a signal interrupts it: the byte count,
/// 0 at end of file, or None when fd is non-blocking and has nothing queued.
pub fn read_once(fd: RawFd, buf: &mut [u8]) -> Result<Option<usize>> {
    loop {
        // SAFETY: buf is a live writable slice of buf.len() bytes.
        let n = unsafe { read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
        if n >= 0 {
            return Ok(Some(n as usize));
        }
        match errno() {
            EINTR => continue,
            EAGAIN => return Ok(None),
            e => return Err(Error::msg(format!("read failed: errno {e}"))),
        }
    }
}

/// Write every byte of `bytes` to `fd`, retrying short writes and EINTR.
pub fn write_all(fd: RawFd, bytes: &[u8]) -> Result<()> {
    let mut sent = 0usize;
    while sent < bytes.len() {
        // SAFETY: the slice from `sent` is valid for `len - sent` bytes.
        let n = unsafe {
            write(
                fd,
                bytes[sent..].as_ptr() as *const c_void,
                bytes.len() - sent,
            )
        };
        if n < 0 {
            let e = errno();
            if e == EINTR {
                continue;
            }
            return Err(Error::msg(format!("write failed: errno {e}")));
        }
        if n == 0 {
            break;
        }
        sent += n as usize;
    }
    Ok(())
}

/// Read `fd` to end-of-file, returning all bytes, or an error once they would pass
/// `cap`, the sender goes `idle` without sending, or the whole read passes `total`.
/// Used to pull a paste payload out of the pipe the compositor writes into: the
/// payload is another app's, of a size and at a pace it chooses, and the read runs
/// on the event loop, so both are bounded. The idle limit restarts after every
/// read, so a slow sender that keeps sending (an image encoded as it goes) is not
/// cut off.
pub fn read_to_end(fd: RawFd, cap: usize, idle: Duration, total: Duration) -> Result<Vec<u8>> {
    let end = Instant::now() + total;
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let now = Instant::now();
        let wait = idle.min(end.saturating_duration_since(now));
        if !wait_for_events(fd, POLLIN, wait) {
            return Err(Error::msg(if Instant::now() >= end {
                format!("the sender took longer than {total:?}")
            } else {
                format!("the sender sent nothing for {idle:?}")
            }));
        }
        let n = match read_once(fd, &mut buf)? {
            Some(0) => break,
            Some(n) => n,
            None => continue,
        };
        // What the far end sends is its choice, not ours, so the read is bounded:
        // refuse past the cap rather than grow a buffer until the editor dies.
        if out.len() + n > cap {
            return Err(Error::msg(format!("more than {cap} bytes to read")));
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// dma-buf sync-file bridging.
// ---------------------------------------------------------------------------

/// Export the fences a writer of `dmabuf` must wait on (the compositor's
/// in-flight reads and writes) as a sync file. `Ok(None)` means the kernel or
/// exporter does not support the ioctl, so the caller should wait on the CPU
/// instead. An already-idle dmabuf yields an already-signaled sync file, which
/// is fine to wait on.
pub fn dmabuf_export_sync_file(dmabuf: RawFd) -> Result<Option<OwnedFd>> {
    let mut arg = DmaBufSyncFile {
        flags: DMA_BUF_SYNC_WRITE,
        fd: -1,
    };
    loop {
        // SAFETY: arg is a live, correctly laid out dma_buf_export_sync_file;
        // the kernel fills in fd on success.
        let rc = unsafe { ioctl(dmabuf, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &mut arg) };
        if rc == 0 {
            // SAFETY: the kernel just returned a fresh sync-file fd we own.
            return Ok(Some(unsafe { OwnedFd::from_raw_fd(arg.fd) }));
        }
        let e = errno();
        if e == EINTR {
            continue;
        }
        if e == ENOTTY || e == EINVAL {
            return Ok(None);
        }
        return Err(Error::msg(format!(
            "DMA_BUF_IOCTL_EXPORT_SYNC_FILE failed: errno {e}"
        )));
    }
}

/// Wait until the fence in sync_file signals, or timeout passes; whether it did.
pub fn wait_sync_file(sync_file: RawFd, timeout: Duration) -> bool {
    wait_for_events(sync_file, POLLIN, timeout)
}

/// Wait until fd has room to write, or timeout passes; whether it does.
pub fn wait_writable(fd: RawFd, timeout: Duration) -> bool {
    wait_for_events(fd, POLLOUT, timeout)
}

/// Wait until every fence on dmabuf (the compositor's reads and writes) signals,
/// or timeout passes; whether they did. A dmabuf polls writable once it is safe
/// to write, which reaches the fences dmabuf_export_sync_file would export, on a
/// kernel that cannot export them.
pub fn wait_dmabuf_writable(dmabuf: RawFd, timeout: Duration) -> bool {
    wait_for_events(dmabuf, POLLOUT, timeout)
}

/// Poll fd for events until one fires or timeout passes. A hang-up or an error
/// counts as ready too, so the caller's next read or check sees it (a pipe whose
/// writer closed reports only a hang-up). An interrupting signal restarts the poll
/// with the time that is left, and the millisecond timeout is rounded up, so the
/// wait never ends early.
fn wait_for_events(fd: RawFd, events: c_short, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let ms = poll_ms(left);
        let mut pfd = PollFd {
            fd,
            events,
            revents: 0,
        };
        // SAFETY: one live PollFd; poll reads events and writes revents only.
        let n = unsafe { poll(&mut pfd, 1, ms) };
        if n > 0 {
            return pfd.revents & (events | POLLERR | POLLHUP) != 0;
        }
        if n == 0 || errno() != EINTR {
            return false;
        }
    }
}

/// Attach `sync` (a sync-file fd) to `dmabuf` as a write fence, so every other
/// user of the dmabuf (the compositor) waits for it before reading. `Ok(false)`
/// means unsupported; the caller should fall back to a CPU wait before letting
/// anyone see the buffer.
pub fn dmabuf_import_sync_file(dmabuf: RawFd, sync: RawFd) -> Result<bool> {
    let arg = DmaBufSyncFile {
        flags: DMA_BUF_SYNC_WRITE,
        fd: sync,
    };
    loop {
        // SAFETY: arg is a live, correctly laid out dma_buf_import_sync_file
        // holding a valid sync-file fd; the kernel only reads it.
        let rc = unsafe { ioctl(dmabuf, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &arg) };
        if rc == 0 {
            return Ok(true);
        }
        let e = errno();
        if e == EINTR {
            continue;
        }
        if e == ENOTTY || e == EINVAL {
            return Ok(false);
        }
        return Err(Error::msg(format!(
            "DMA_BUF_IOCTL_IMPORT_SYNC_FILE failed: errno {e}"
        )));
    }
}

// ---------------------------------------------------------------------------
// DRM sync objects (explicit sync, wp_linux_drm_syncobj_v1).
// ---------------------------------------------------------------------------

/// `struct drm_syncobj_create`: the kernel writes `handle`.
#[repr(C)]
struct DrmSyncobjCreate {
    handle: u32,
    flags: u32,
}

/// `struct drm_syncobj_handle`: trades a syncobj `handle` for a shareable `fd`
/// (export) or the reverse. The kernel's `drm.h` carries the timeline `point`
/// field, so the struct is 24 bytes, not the classic 16; [`drm_iowr`] takes the
/// size from here so the ioctl encoding can never drift from the ABI.
#[repr(C)]
struct DrmSyncobjHandle {
    handle: u32,
    flags: u32,
    fd: c_int,
    pad: u32,
    point: u64,
}

/// `struct drm_syncobj_transfer`: copy the fence at (`src_handle`, `src_point`)
/// to (`dst_handle`, `dst_point`), moving between timeline points and the
/// point-0 of a binary syncobj.
#[repr(C)]
struct DrmSyncobjTransfer {
    src_handle: u32,
    dst_handle: u32,
    src_point: u64,
    dst_point: u64,
    flags: u32,
    pad: u32,
}

/// `DRM_SYNCOBJ_CREATE_SIGNALED`: start the object already signaled.
const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1;
/// `DRM_SYNCOBJ_{HANDLE_TO_FD_FLAGS_EXPORT,FD_TO_HANDLE_FLAGS_IMPORT}_SYNC_FILE`:
/// read/write a sync file at the binary syncobj's point 0 rather than moving the
/// syncobj object itself. Both directions use the same flag value.
const DRM_SYNCOBJ_SYNC_FILE: u32 = 1;

/// `DRM_IOWR('d', nr, struct)`: the DRM ioctl request encoding. Deriving the
/// size from `size_of` means a struct edit updates the ioctl number with it.
const fn drm_iowr(nr: u32, size: usize) -> c_ulong {
    const DIR_READ_WRITE: c_ulong = 3 << 30;
    const DRM_TYPE: c_ulong = 0x64 << 8; // 'd'
    DIR_READ_WRITE | ((size as c_ulong) << 16) | DRM_TYPE | nr as c_ulong
}

const DRM_IOCTL_SYNCOBJ_CREATE: c_ulong = drm_iowr(0xBF, mem::size_of::<DrmSyncobjCreate>());
const DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: c_ulong = drm_iowr(0xC1, mem::size_of::<DrmSyncobjHandle>());
const DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: c_ulong = drm_iowr(0xC2, mem::size_of::<DrmSyncobjHandle>());
const DRM_IOCTL_SYNCOBJ_TRANSFER: c_ulong = drm_iowr(0xCC, mem::size_of::<DrmSyncobjTransfer>());
/// A transfer or wait flag: wait for the point's fence to be attached.
const DRM_SYNCOBJ_WAIT_FOR_SUBMIT: u32 = 1 << 1;
/// A wait flag: a point is done once it has a fence, signaled or not.
const DRM_SYNCOBJ_WAIT_AVAILABLE: u32 = 1 << 2;

/// `struct drm_syncobj_timeline_wait`: wait on points of several timelines. The
/// handles and points are user pointers to arrays of count_handles entries, and
/// the timeout is absolute CLOCK_MONOTONIC.
#[repr(C)]
struct DrmSyncobjTimelineWait {
    handles: u64,
    points: u64,
    timeout_nsec: i64,
    count_handles: u32,
    flags: u32,
    first_signaled: u32,
    pad: u32,
    deadline_nsec: u64,
}

const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: c_ulong =
    drm_iowr(0xCA, mem::size_of::<DrmSyncobjTimelineWait>());

/// Open the GPU's DRM render node (`/dev/dri/renderD<minor>`) read-write, for
/// creating the sync objects that back explicit sync. Render nodes need no DRM
/// master, so a plain client can open one.
#[allow(
    clippy::disallowed_methods,
    reason = "a startup device open for the GPU, outside the rule"
)]
pub fn open_drm_render_node(minor: u32) -> Result<OwnedFd> {
    let path = format!("/dev/dri/renderD{minor}");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| Error::msg(format!("open {path}: {e}")))?;
    Ok(OwnedFd::from(file))
}

/// Create a DRM sync object on `drm` (a render-node fd); returns its handle.
/// `signaled` starts it already signaled.
pub fn drm_syncobj_create(drm: RawFd, signaled: bool) -> Result<u32> {
    let mut arg = DrmSyncobjCreate {
        handle: 0,
        flags: if signaled {
            DRM_SYNCOBJ_CREATE_SIGNALED
        } else {
            0
        },
    };
    // SAFETY: arg is a live, correctly laid out drm_syncobj_create; the kernel
    // writes handle on success.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_CREATE, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_CREATE",
    )?;
    Ok(arg.handle)
}

/// Import `sync_file` as the fence at `handle`'s point 0 (a binary syncobj).
fn drm_syncobj_import_sync_file(drm: RawFd, handle: u32, sync_file: RawFd) -> Result<()> {
    let mut arg = DrmSyncobjHandle {
        handle,
        flags: DRM_SYNCOBJ_SYNC_FILE,
        fd: sync_file,
        pad: 0,
        point: 0,
    };
    // SAFETY: arg is a live drm_syncobj_handle; the kernel reads handle and fd.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE (import sync file)",
    )
}

/// Export the fence at `handle`'s point 0 (a binary syncobj) as a sync file.
fn drm_syncobj_export_sync_file(drm: RawFd, handle: u32) -> Result<OwnedFd> {
    let mut arg = DrmSyncobjHandle {
        handle,
        flags: DRM_SYNCOBJ_SYNC_FILE,
        fd: -1,
        pad: 0,
        point: 0,
    };
    // SAFETY: arg is a live drm_syncobj_handle; the kernel writes fd on success.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD (export sync file)",
    )?;
    // SAFETY: the kernel handed us ownership of this sync-file fd.
    Ok(unsafe { OwnedFd::from_raw_fd(arg.fd) })
}

/// Copy the fence at (`src`, `src_point`) to (`dst`, `dst_point`). flags is 0,
/// or DRM_SYNCOBJ_WAIT_FOR_SUBMIT to wait for a source point that has no fence
/// yet instead of failing on it.
fn drm_syncobj_transfer(
    drm: RawFd,
    src: u32,
    src_point: u64,
    dst: u32,
    dst_point: u64,
    flags: u32,
) -> Result<()> {
    let arg = DrmSyncobjTransfer {
        src_handle: src,
        dst_handle: dst,
        src_point,
        dst_point,
        flags,
        pad: 0,
    };
    // SAFETY: arg is a live drm_syncobj_transfer; the kernel only reads it.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_TRANSFER, &arg) },
        "DRM_IOCTL_SYNCOBJ_TRANSFER",
    )
}

/// Export sync object `handle` as a shareable DRM syncobj fd (the object itself,
/// not a sync file), to hand a whole timeline to the compositor over
/// `wp_linux_drm_syncobj_manager_v1.import_timeline`.
pub fn drm_syncobj_export_fd(drm: RawFd, handle: u32) -> Result<OwnedFd> {
    let mut arg = DrmSyncobjHandle {
        handle,
        flags: 0,
        fd: -1,
        pad: 0,
        point: 0,
    };
    // SAFETY: arg is a live, correctly laid out drm_syncobj_handle; the kernel
    // writes fd on success.
    ok_or_errno(
        unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &mut arg) },
        "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD",
    )?;
    // SAFETY: the kernel handed us ownership of this syncobj fd.
    Ok(unsafe { OwnedFd::from_raw_fd(arg.fd) })
}

/// Publish `sync_file` (a render-done fence) at timeline `point` of `timeline`,
/// via the caller-owned binary `scratch` syncobj: import into scratch point 0,
/// then transfer to the timeline point. The compositor then waits on this point
/// as the frame's acquire fence.
pub fn drm_syncobj_sync_file_to_point(
    drm: RawFd,
    sync_file: RawFd,
    timeline: u32,
    point: u64,
    scratch: u32,
) -> Result<()> {
    drm_syncobj_import_sync_file(drm, scratch, sync_file)?;
    drm_syncobj_transfer(drm, scratch, 0, timeline, point, 0)
}

/// Put an already-signaled fence at a timeline point, copied from the caller's
/// binary syncobj signaled (created signaled, never re-armed). This is the
/// acquire point of a frame the CPU already waited out.
pub fn drm_syncobj_signal_point(
    drm: RawFd,
    timeline: u32,
    point: u64,
    signaled: u32,
) -> Result<()> {
    drm_syncobj_transfer(drm, signaled, 0, timeline, point, 0)
}

/// Whether timeline point of timeline holds a fence yet, signaled or not. It does
/// not wait: a timeout of 0 has already passed, so the kernel answers at once.
pub fn drm_syncobj_point_available(drm: RawFd, timeline: u32, point: u64) -> Result<bool> {
    let mut arg = DrmSyncobjTimelineWait {
        handles: &timeline as *const u32 as u64,
        points: &point as *const u64 as u64,
        timeout_nsec: 0,
        count_handles: 1,
        // Without WAIT_FOR_SUBMIT a point with no fence is an error, not "not yet".
        flags: DRM_SYNCOBJ_WAIT_FOR_SUBMIT | DRM_SYNCOBJ_WAIT_AVAILABLE,
        first_signaled: 0,
        pad: 0,
        deadline_nsec: 0,
    };
    loop {
        // SAFETY: arg is a live drm_syncobj_timeline_wait whose handle and point
        // pointers name one live u32 and one live u64 for the whole call.
        let rc = unsafe { ioctl(drm, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &mut arg) };
        if rc == 0 {
            return Ok(true);
        }
        match errno() {
            EINTR => continue,
            ETIME => return Ok(false),
            e => {
                return Err(Error::msg(format!(
                    "DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT failed: errno {e}"
                )));
            }
        }
    }
}

/// Export timeline `point` of `timeline` as a sync file, via the caller-owned
/// binary `scratch` syncobj: transfer the point to scratch point 0, then export
/// it. Used to turn the compositor's release point into a fence the next render
/// into that buffer waits on. With wait_for_submit, a point nobody has attached
/// a fence to yet is waited for, up to the kernel's bound, instead of failing.
pub fn drm_syncobj_point_to_sync_file(
    drm: RawFd,
    timeline: u32,
    point: u64,
    scratch: u32,
    wait_for_submit: bool,
) -> Result<OwnedFd> {
    let flags = if wait_for_submit {
        DRM_SYNCOBJ_WAIT_FOR_SUBMIT
    } else {
        0
    };
    drm_syncobj_transfer(drm, timeline, point, scratch, 0, flags)?;
    drm_syncobj_export_sync_file(drm, scratch)
}

// ---------------------------------------------------------------------------
// Runtime library loading.
// ---------------------------------------------------------------------------

/// A library opened with `dlopen`, closed on drop. Symbols looked up from it
/// are raw pointers; the caller owns the transmute into the right function
/// type and must not outlive the library.
pub struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    /// Open `name` (a soname like `libvulkan.so.1`), resolving all symbols now.
    /// A missing or unloadable library is a clean `Err`, which is how an
    /// optional backend discovers it is unavailable.
    pub fn open(name: &CStr) -> Result<Self> {
        // SAFETY: name is a valid NUL-terminated string; dlopen only reads it.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(Error::msg(format!(
                "dlopen {} failed",
                name.to_string_lossy()
            )));
        }
        Ok(Self { handle })
    }

    /// Look up `symbol`, or `None` if the library does not export it.
    pub fn sym(&self, symbol: &CStr) -> Option<*mut c_void> {
        // SAFETY: handle is a live dlopen handle; symbol is NUL-terminated.
        let p = unsafe { dlsym(self.handle, symbol.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        // SAFETY: handle came from dlopen and is closed exactly once.
        unsafe { dlclose(self.handle) };
    }
}

/// Walk the control buffer and collect every fd from SCM_RIGHTS messages.
fn parse_cmsgs(cbuf: &CmsgBuf, controllen: usize, out: &mut Vec<OwnedFd>) {
    let hdr_sz = mem::size_of::<CmsgHdr>();
    let base = cbuf.0.as_ptr();
    let mut off = 0usize;
    while off + hdr_sz <= controllen {
        // SAFETY: off + hdr_sz is within the control buffer.
        let hdr: CmsgHdr = unsafe { core::ptr::read_unaligned(base.add(off) as *const CmsgHdr) };
        let len = hdr.cmsg_len;
        if len < hdr_sz || off + len > controllen {
            break;
        }
        if hdr.cmsg_level == SOL_SOCKET && hdr.cmsg_type == SCM_RIGHTS {
            let data_off = off + cmsg_align(hdr_sz);
            let data_len = len - cmsg_align(hdr_sz);
            for i in 0..(data_len / mem::size_of::<RawFd>()) {
                // SAFETY: data_off + i*4 stays within the cmsg data region.
                let fd = unsafe {
                    core::ptr::read_unaligned(
                        base.add(data_off + i * mem::size_of::<RawFd>()) as *const RawFd
                    )
                };
                // SAFETY: the kernel just handed us this fd via SCM_RIGHTS.
                out.push(unsafe { OwnedFd::from_raw_fd(fd) });
            }
        }
        let adv = cmsg_align(len);
        if adv == 0 {
            break;
        }
        off += adv;
    }
}

/// Whether `fd`, a sync file, carries a signaled fence: its fd turns readable
/// exactly then, so a zero-timeout poll reads the state without waiting.
#[cfg(test)]
pub(crate) fn fd_is_signaled(fd: RawFd) -> bool {
    let mut set = PollSet::new();
    let slot = set.add(fd);
    set.wait(Some(Duration::ZERO)).is_ok() && set.readable(slot)
}

/// The first usable DRM render node, or `None` on a machine without one, so a
/// test that needs it skips rather than fails.
#[cfg(test)]
pub(crate) fn open_any_render_node() -> Option<OwnedFd> {
    for entry in std::fs::read_dir("/dev/dri").ok()?.flatten() {
        let minor = entry
            .file_name()
            .to_str()
            .and_then(|n| n.strip_prefix("renderD"))
            .and_then(|n| n.parse::<u32>().ok());
        if let Some(minor) = minor
            && let Ok(fd) = open_drm_render_node(minor)
        {
            return Some(fd);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd;

    use crate::platform::ffi::*;

    #[test]
    fn a_wait_holds_until_its_deadline_and_returns_once_the_fd_is_ready() {
        let (read_end, write_end) = pipe().expect("pipe");
        let timeout = Duration::from_millis(30);
        let started = Instant::now();
        assert!(
            !wait_sync_file(read_end.as_raw_fd(), timeout),
            "nothing to read yet"
        );
        assert!(started.elapsed() >= timeout, "the wait must not end early");

        write_all(write_end.as_raw_fd(), b"x").expect("write");
        let started = Instant::now();
        assert!(wait_sync_file(read_end.as_raw_fd(), Duration::from_secs(5)));
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "a ready fd returns at once"
        );
    }

    #[test]
    fn a_socket_with_no_room_wakes_the_poll_once_its_peer_reads() {
        use std::io::Read;
        use std::os::unix::net::UnixStream;
        let (ours, mut theirs) = UnixStream::pair().expect("a socket pair");
        let fd = ours.as_raw_fd();
        let chunk = [0u8; 4096];
        while send_some(fd, &chunk, &[]).expect("send").is_some() {}
        let mut set = PollSet::new();
        let slot = set.add_writable(fd);
        set.wait(Some(Duration::from_millis(10))).expect("poll");
        assert!(!set.readable(slot) && !set.writable(slot), "no room yet");
        theirs.set_nonblocking(true).expect("non-blocking peer");
        let mut buf = [0u8; 65536];
        while theirs.read(&mut buf).is_ok_and(|n| n > 0) {}
        set.wait(Some(Duration::from_secs(5))).expect("poll");
        assert!(set.writable(slot), "room again once the peer read");
    }

    #[test]
    fn a_signal_makes_the_poll_return_and_a_drain_quiets_it() {
        let wake = eventfd().expect("eventfd");
        let signal = wake.try_clone().expect("a duplicate");
        let mut poll = PollSet::new();
        let slot = poll.add(wake.as_raw_fd());
        event_signal(signal.as_raw_fd());
        event_signal(signal.as_raw_fd());
        poll.wait(Some(Duration::from_secs(10))).expect("poll");
        assert!(poll.readable(slot), "a signal wakes the poll");
        event_drain(wake.as_raw_fd());
        poll.wait(Some(Duration::ZERO)).expect("poll");
        assert!(!poll.readable(slot), "one drain clears every signal");
        // Draining an empty count is not an error, and leaves it quiet.
        event_drain(wake.as_raw_fd());
        poll.wait(Some(Duration::ZERO)).expect("poll");
        assert!(!poll.readable(slot));
    }

    #[test]
    fn poll_set_reports_write_readiness_only_when_asked() {
        let (ours, _theirs) = std::os::unix::net::UnixStream::pair().expect("a socket pair");
        let mut poll = PollSet::new();
        let slot = poll.add(ours.as_raw_fd());
        poll.wait(Some(Duration::ZERO)).expect("poll");
        assert!(!poll.writable(slot), "room to write is not asked for");
        assert!(!poll.readable(slot));
        poll.clear();
        let slot = poll.add_writable(ours.as_raw_fd());
        poll.wait(Some(Duration::ZERO)).expect("poll");
        assert!(poll.writable(slot), "an empty socket has room");
    }

    #[test]
    fn a_timeout_past_the_clock_waits_for_the_fd() {
        let wake = eventfd().expect("eventfd");
        event_signal(wake.as_raw_fd());
        let mut poll = PollSet::new();
        let slot = poll.add(wake.as_raw_fd());
        poll.wait(Some(Duration::MAX)).expect("poll");
        assert!(poll.readable(slot));
    }

    #[test]
    fn an_event_loop_poll_does_not_wake_before_its_timeout() {
        let (read_end, _write_end) = pipe().expect("pipe");
        // Between two whole milliseconds, where a truncating conversion wakes early.
        let timeout = Duration::from_micros(1500);
        let started = Instant::now();
        let mut set = PollSet::new();
        let slot = set.add(read_end.as_raw_fd());
        set.wait(Some(timeout)).expect("poll");
        assert!(!set.readable(slot), "nothing to read");
        assert!(
            started.elapsed() >= timeout,
            "woke after {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn a_paste_read_gives_up_on_a_sender_that_never_writes() {
        // The write end stays open and silent, as a clipboard owner that accepted
        // the receive and then hung would leave it.
        let (read_end, _write_end) = pipe().expect("pipe");
        let idle = Duration::from_millis(30);
        let started = Instant::now();
        assert!(read_to_end(read_end.as_raw_fd(), 1024, idle, Duration::from_secs(10)).is_err());
        let waited = started.elapsed();
        assert!(waited >= idle, "the read waits out its idle limit");
        assert!(waited < Duration::from_secs(2), "and no longer");
    }

    #[test]
    fn a_paste_read_keeps_a_slow_sender_that_keeps_sending() {
        // Each chunk comes after a pause shorter than the idle limit, and the whole
        // send takes longer than one idle limit, so only a limit that restarts after
        // each read lets it through.
        let (read_end, write_end) = pipe().expect("pipe");
        let sender = std::thread::spawn(move || {
            for _ in 0..4 {
                std::thread::sleep(Duration::from_millis(40));
                write_all(write_end.as_raw_fd(), b"chunk").expect("write");
            }
        });
        let idle = Duration::from_millis(100);
        let got = read_to_end(read_end.as_raw_fd(), 1024, idle, Duration::from_secs(10));
        sender.join().expect("the sender finishes");
        assert_eq!(got.expect("the whole send"), b"chunkchunkchunkchunk");
    }

    #[test]
    fn a_paste_read_returns_what_was_sent_and_refuses_past_its_cap() {
        let (read_end, write_end) = pipe().expect("pipe");
        write_all(write_end.as_raw_fd(), b"pasted").expect("write");
        drop(write_end);
        let (idle, total) = (Duration::from_secs(5), Duration::from_secs(10));
        let bytes = read_to_end(read_end.as_raw_fd(), 1024, idle, total);
        assert_eq!(bytes.expect("read to the end"), b"pasted");

        let (read_end, write_end) = pipe().expect("pipe");
        write_all(write_end.as_raw_fd(), &[0; 64]).expect("write");
        drop(write_end);
        assert!(read_to_end(read_end.as_raw_fd(), 63, idle, total).is_err());
    }

    #[test]
    fn cmsg_math_matches_one_fd() {
        // On a 64-bit ABI: aligned header is 16, CMSG_LEN(4)=20, CMSG_SPACE(4)=24.
        assert_eq!(cmsg_align(mem::size_of::<CmsgHdr>()), 16);
        assert_eq!(cmsg_len(4), 20);
        assert_eq!(cmsg_space(4), 24);
    }

    #[test]
    fn ok_or_errno_maps_zero_to_ok_and_nonzero_to_a_named_error() {
        assert!(ok_or_errno(0, "DRM_IOCTL_X").is_ok());
        let err = ok_or_errno(-1, "DRM_IOCTL_X").unwrap_err();
        assert!(err.to_string().contains("DRM_IOCTL_X failed: errno"));
    }

    /// The length handed to `read_mapped` is the compositor's claim about a file
    /// the compositor owns. A claim larger than the file must be refused: mapping
    /// it succeeds, and reading the bytes past the end raises SIGBUS, killing the
    /// process where no `Result` can intervene.
    #[test]
    fn read_mapped_refuses_a_length_past_the_end_of_the_file() {
        let path = std::env::temp_dir().join(format!("bnknotes-mapped-{}", std::process::id()));
        std::fs::write(&path, b"keymap").expect("write fixture");
        let file = std::fs::File::open(&path).expect("open fixture");
        let fd = file.as_raw_fd();

        assert_eq!(read_mapped(fd, 6).expect("exact length"), b"keymap");
        assert_eq!(read_mapped(fd, 3).expect("short length"), b"key");
        let err = read_mapped(fd, 4096).expect_err("a length past the end must be refused");
        assert!(err.to_string().contains("holding 6"), "got: {err}");

        std::fs::remove_file(&path).ok();
    }

    // The DRM syncobj ioctls talk straight to the kernel, so their request
    // numbers must match `DRM_IOWR(0xNN, struct)` exactly. These are computed
    // from the struct sizes; pin them against the values a C compiler emits
    // from the kernel's `drm.h`, where drm_syncobj_handle carries the timeline
    // `point` field (24 bytes).
    #[test]
    fn drm_syncobj_ioctl_numbers_match_the_abi() {
        assert_eq!(mem::size_of::<DrmSyncobjCreate>(), 8);
        assert_eq!(mem::size_of::<DrmSyncobjHandle>(), 24);
        assert_eq!(mem::size_of::<DrmSyncobjTransfer>(), 32);
        assert_eq!(mem::size_of::<DrmSyncobjTimelineWait>(), 48);
        assert_eq!(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, 0xC030_64CA);
        assert_eq!(DRM_IOCTL_SYNCOBJ_CREATE, 0xC008_64BF);
        assert_eq!(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, 0xC018_64C1);
        assert_eq!(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, 0xC018_64C2);
        assert_eq!(DRM_IOCTL_SYNCOBJ_TRANSFER, 0xC020_64CC);
    }

    // A real round-trip against the kernel's DRM syncobj interface: push a
    // signaled fence into a timeline point and pull it back out, the exact
    // plumbing the present path uses to publish a frame's acquire fence and
    // later read a buffer's release fence. No compositor, no GPU submission.
    // Skips on a machine with no render node, where there is nothing to drive.
    #[test]
    fn drm_syncobj_round_trips_a_fence_through_a_timeline_point() {
        let Some(drm) = open_any_render_node() else {
            let app = env!("CARGO_PKG_NAME");
            eprintln!("{app}: no DRM render node; skipping syncobj round-trip");
            return;
        };
        let fd = drm.as_raw_fd();

        // A syncobj born signaled must export an already-signaled sync file;
        // this also covers create(signaled) and export_sync_file on their own.
        let src = drm_syncobj_create(fd, true).expect("create signaled syncobj");
        let signaled = drm_syncobj_export_sync_file(fd, src).expect("export sync file");
        assert!(
            fd_is_signaled(signaled.as_raw_fd()),
            "a syncobj created signaled must export a signaled fence",
        );

        // Publish that fence at a timeline point, then read the point back as a
        // fresh sync file; it must survive both transfers still signaled. This
        // exercises import_sync_file, transfer both directions (binary point 0
        // to a timeline point and back), and export_sync_file.
        let timeline = drm_syncobj_create(fd, false).expect("create timeline syncobj");
        let scratch = drm_syncobj_create(fd, false).expect("create scratch syncobj");
        const POINT: u64 = 42;
        drm_syncobj_sync_file_to_point(fd, signaled.as_raw_fd(), timeline, POINT, scratch)
            .expect("publish fence to timeline point");
        let round_tripped = drm_syncobj_point_to_sync_file(fd, timeline, POINT, scratch, false)
            .expect("read timeline point back as a sync file");
        assert!(
            fd_is_signaled(round_tripped.as_raw_fd()),
            "the fence must stay signaled across the timeline round-trip",
        );

        // A point published from the signaled syncobj (a CPU-waited frame's
        // acquire point) reads back signaled, and a second publish still works,
        // so the source is not consumed.
        for point in [POINT + 1, POINT + 2] {
            drm_syncobj_signal_point(fd, timeline, point, src).expect("signal point");
            let read = drm_syncobj_point_to_sync_file(fd, timeline, point, scratch, false)
                .expect("read the signaled point back");
            assert!(
                fd_is_signaled(read.as_raw_fd()),
                "a point published from the signaled syncobj must read back signaled",
            );
        }
        // Dropping `drm` closes the render node, freeing every syncobj on it.
    }

    /// A scratch directory unique to this test, emptied first.
    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bnknotes-rename-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("make the scratch dir");
        dir
    }

    #[test]
    fn rename_no_replace_moves_an_entry_to_a_free_name() {
        let dir = scratch_dir("free");
        std::fs::write(dir.join("a.md"), b"a").unwrap();
        rename_no_replace(&dir.join("a.md"), &dir.join("b.md")).unwrap();
        assert!(!dir.join("a.md").exists());
        assert_eq!(std::fs::read(dir.join("b.md")).unwrap(), b"a");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rename_no_replace_leaves_an_existing_file_alone() {
        let dir = scratch_dir("file");
        std::fs::write(dir.join("a.md"), b"a").unwrap();
        std::fs::write(dir.join("b.md"), b"b").unwrap();
        let err = rename_no_replace(&dir.join("a.md"), &dir.join("b.md")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(dir.join("a.md")).unwrap(), b"a");
        assert_eq!(std::fs::read(dir.join("b.md")).unwrap(), b"b");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rename_no_replace_leaves_an_existing_empty_folder_alone() {
        // A plain rename of a folder onto an empty one replaces it without a word.
        let dir = scratch_dir("folder");
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::write(dir.join("a/note.md"), b"n").unwrap();
        std::fs::create_dir_all(dir.join("b")).unwrap();
        let err = rename_no_replace(&dir.join("a"), &dir.join("b")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(dir.join("a/note.md").exists());
        assert!(dir.join("b").is_dir());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_group_kill_targets_only_a_group_of_its_own() {
        // Negated, 0 is the caller's own group and 1 is every process the user may
        // signal, so neither reaches kill.
        assert!(group_target(0).is_err());
        assert!(group_target(1).is_err());
        assert_eq!(group_target(2).unwrap(), -2);
        assert_eq!(
            group_target(c_int::MAX.unsigned_abs()).unwrap(),
            -c_int::MAX
        );
        assert!(group_target(c_int::MAX.unsigned_abs() + 1).is_err());
        assert!(group_target(u32::MAX).is_err());
    }
}
