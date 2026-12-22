//! The user-space instructions this thread retires, from the kernel's performance
//! counters. The count follows the work the code does, and hardly moves with the
//! machine's load or with where the code lands in the binary.
//!
//! On a hybrid CPU each core type has its own counter that sees only its own cores,
//! so one is opened per type and their counts are summed.

use core::ffi::{c_int, c_long};
use std::fs::File;
use std::io::Read;
use std::os::fd::{FromRawFd, OwnedFd};

/// The original, version-0 layout of struct perf_event_attr. The kernel accepts this
/// shorter struct and reads the later fields as zero.
#[repr(C)]
struct PerfEventAttr {
    kind: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    bp_type: u32,
    config1: u64,
}

const PERF_ATTR_SIZE_VER0: u32 = 64;
const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
/// Bits of the flags word: leave out what the kernel and a hypervisor retire.
const EXCLUDE_KERNEL: u64 = 1 << 5;
const EXCLUDE_HV: u64 = 1 << 6;
const PERF_FLAG_FD_CLOEXEC: c_long = 8;
#[cfg(target_arch = "x86_64")]
const SYS_PERF_EVENT_OPEN: c_long = 298;
#[cfg(target_arch = "aarch64")]
const SYS_PERF_EVENT_OPEN: c_long = 241;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}

/// A hybrid CPU's core types, as the kernel names their counters.
const CORE_TYPES: [&str; 2] = ["cpu_core", "cpu_atom"];

/// Open counters for the calling thread.
pub(super) struct Counter {
    files: Vec<File>,
}

impl Counter {
    /// `None` where the kernel refuses performance events.
    pub(super) fn open() -> Option<Counter> {
        let types: Vec<u32> = CORE_TYPES.into_iter().filter_map(pmu_type).collect();
        let files = if types.is_empty() {
            vec![open_counter(None)?]
        } else {
            types
                .into_iter()
                .map(|pmu| open_counter(Some(pmu)))
                .collect::<Option<_>>()?
        };
        Some(Counter { files })
    }

    /// The instructions retired so far, or `None` if a read fails.
    pub(super) fn read(&mut self) -> Option<u64> {
        let mut total = 0u64;
        for file in &mut self.files {
            let mut bytes = [0; 8];
            file.read_exact(&mut bytes).ok()?;
            total = total.saturating_add(u64::from_ne_bytes(bytes));
        }
        Some(total)
    }
}

/// The number the kernel gave a core type's counter, or `None` if the CPU has no
/// such type.
fn pmu_type(name: &str) -> Option<u32> {
    let path = format!("/sys/bus/event_source/devices/{name}/type");
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Open an instruction counter for the calling thread, on one core type's counter or
/// on the generic one. Reading the file yields the count as a native-endian u64.
fn open_counter(pmu: Option<u32>) -> Option<File> {
    let attr = PerfEventAttr {
        kind: PERF_TYPE_HARDWARE,
        size: PERF_ATTR_SIZE_VER0,
        config: pmu.map_or(0, |pmu| u64::from(pmu) << 32) | PERF_COUNT_HW_INSTRUCTIONS,
        sample_period: 0,
        sample_type: 0,
        read_format: 0,
        flags: EXCLUDE_KERNEL | EXCLUDE_HV,
        wakeup_events: 0,
        bp_type: 0,
        config1: 0,
    };
    let (pid, cpu, group): (c_long, c_long, c_long) = (0, -1, -1);
    // SAFETY: attr is a complete version-0 struct that outlives the call. Pid 0 with
    // cpu -1 counts the calling thread on any CPU, and group -1 opens it alone.
    let fd = unsafe {
        syscall(
            SYS_PERF_EVENT_OPEN,
            &attr as *const PerfEventAttr,
            pid,
            cpu,
            group,
            PERF_FLAG_FD_CLOEXEC,
        )
    };
    let fd = c_int::try_from(fd).ok().filter(|fd| *fd >= 0)?;
    // SAFETY: fd is a fresh descriptor from the kernel that nothing else owns.
    Some(File::from(unsafe { OwnedFd::from_raw_fd(fd) }))
}

#[cfg(test)]
mod tests {
    use crate::dev::instructions::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn the_attribute_struct_matches_the_abi() {
        assert_eq!(size_of::<PerfEventAttr>(), PERF_ATTR_SIZE_VER0 as usize);
        assert_eq!(offset_of!(PerfEventAttr, config), 8);
        assert_eq!(offset_of!(PerfEventAttr, read_format), 32);
        assert_eq!(offset_of!(PerfEventAttr, flags), 40);
        assert_eq!(offset_of!(PerfEventAttr, wakeup_events), 48);
        assert_eq!(offset_of!(PerfEventAttr, config1), 56);
    }
}
