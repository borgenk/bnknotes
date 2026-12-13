// A preload library that models slow storage: it charges units of latency for libc filesystem
// calls under labeled path prefixes, logs the main thread's calls with a backtrace, and times
// each pass of the main loop.
//
// Env: SLOWFS_PREFIXES="vault=/abs,config=/abs"  SLOWFS_LOG=/abs/log
//      SLOWFS_LAT_US=<sleep per unit, 0 = count only>
//      SLOWFS_HOLD=<label> SLOWFS_HOLD_FLAG=/abs/file: calls under the label block while
//      the file exists.
// Unit model (a cold cache or a network round trip per operation):
//   open/stat/opendir/rename/unlink/mkdir/rmdir/realpath/readlink/flock/inotify_add_watch = 1
//   a stat of an open descriptor = 1; a rename is charged to either end's label
//   readdir = 1 per 128 entries; first read on an fd = 1, then 1 per MiB
//   write = 0 (buffered); close of a written fd = 1 (flush); fsync/fdatasync = 2
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <link.h>
#include <limits.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define MAXFD 65536
static unsigned char fdlabel[MAXFD];
static unsigned char fdwritten[MAXFD];
static unsigned char fdread[MAXFD];
static unsigned int fdentries[MAXFD];
static unsigned long long fdbytes[MAXFD];

static struct { char path[PATH_MAX]; size_t len; char name[16]; } pre[16];
static int npre;
static long lat_us;
static char hold_label[16];
static char hold_flag[PATH_MAX];
static int logfd = -1;
static int ready;
static pid_t pid;
static unsigned long exe_lo, exe_hi, exe_bias;
static __thread int guard;

static long long iter_start, iter_units, iter_ops;
static int iter_first = 1;

static ssize_t (*r_write)(int, const void *, size_t);

static long long now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}
static int is_main(void) { return syscall(SYS_gettid) == pid; }

static int match(const char *p) {
    for (int i = 0; i < npre; i++)
        if (strncmp(p, pre[i].path, pre[i].len) == 0 &&
            (pre[i].path[pre[i].len - 1] == '/' || p[pre[i].len] == '/' || p[pre[i].len] == 0))
            return i + 1;
    return 0;
}

static int classify(int dirfd, const char *path) {
    if (!ready || guard || !path) return 0;
    if (path[0] == '/') return match(path);
    // An empty path names the descriptor itself, as fstat through statx does.
    if (dirfd != AT_FDCWD) return (dirfd >= 0 && dirfd < MAXFD) ? fdlabel[dirfd] : 0;
    if (path[0] == 0) return 0;
    char cwd[PATH_MAX], full[2 * PATH_MAX + 2];
    if (!getcwd(cwd, sizeof cwd)) return 0;
    snprintf(full, sizeof full, "%s/%s", cwd, path);
    return match(full);
}

static void logline(const char *buf, size_t n) {
    if (logfd >= 0 && r_write) r_write(logfd, buf, n);
}

// Block while the hold flag exists, when the call's label is the held one.
static void hold(int label) {
    if (!hold_label[0] || !hold_flag[0] || strcmp(pre[label - 1].name, hold_label) != 0) return;
    struct stat st;
    while (syscall(SYS_newfstatat, AT_FDCWD, hold_flag, &st, 0) == 0) {
        struct timespec ts = {0, 10000000};
        nanosleep(&ts, NULL);
    }
}

// Count a call. errno is left as the caller had it: readdir's caller tells the
// end of a folder from a failed read by it.
static void charge(int label, const char *op, int units, int fd, const char *path) {
    if (!label || units <= 0) return;
    int saved = errno;
    guard = 1;
    hold(label);
    int main = is_main();
    long long t = now_ns();
    if (lat_us > 0) {
        long long us = (long long)units * lat_us;
        struct timespec ts = {us / 1000000, (us % 1000000) * 1000};
        while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
    }
    char line[8192];
    int n = snprintf(line, sizeof line, "OP %lld %c %s %s %d %d %s |", t, main ? 'M' : 'B',
                     pre[label - 1].name, op, units, fd, path ? path : "-");
    if (main) {
        iter_units += units;
        iter_ops += 1;
        void *frames[64];
        int k = backtrace(frames, 64);
        for (int i = 1; i < k && n < (int)sizeof line - 32; i++) {
            unsigned long a = (unsigned long)frames[i];
            if (a >= exe_lo && a < exe_hi) n += snprintf(line + n, sizeof line - n, " %lx", a - exe_bias - 1);
        }
    }
    if (n > (int)sizeof line - 2) n = sizeof line - 2;
    line[n++] = '\n';
    logline(line, n);
    guard = 0;
    errno = saved;
}

static int phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size; (void)data;
    if (info->dlpi_name && info->dlpi_name[0]) return 0;
    exe_bias = info->dlpi_addr;
    unsigned long lo = ~0UL, hi = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD) continue;
        unsigned long s = info->dlpi_addr + ph->p_vaddr, e = s + ph->p_memsz;
        if (s < lo) lo = s;
        if (e > hi) hi = e;
    }
    exe_lo = lo; exe_hi = hi;
    return 1;
}

__attribute__((constructor)) static void init(void) {
    guard = 1;
    pid = getpid();
    r_write = dlsym(RTLD_NEXT, "write");
    const char *log = getenv("SLOWFS_LOG");
    if (log) logfd = open(log, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    const char *lat = getenv("SLOWFS_LAT_US");
    lat_us = lat ? atol(lat) : 0;
    const char *held = getenv("SLOWFS_HOLD");
    const char *flag = getenv("SLOWFS_HOLD_FLAG");
    if (held && flag) {
        snprintf(hold_label, sizeof hold_label, "%s", held);
        snprintf(hold_flag, sizeof hold_flag, "%s", flag);
    }
    const char *p = getenv("SLOWFS_PREFIXES");
    if (p) {
        char buf[4096];
        snprintf(buf, sizeof buf, "%s", p);
        for (char *tok = strtok(buf, ","); tok && npre < 16; tok = strtok(NULL, ",")) {
            char *eq = strchr(tok, '=');
            if (!eq || !eq[1]) continue;
            *eq = 0;
            snprintf(pre[npre].name, sizeof pre[npre].name, "%s", tok);
            snprintf(pre[npre].path, sizeof pre[npre].path, "%s", eq + 1);
            pre[npre].len = strlen(pre[npre].path);
            npre++;
        }
    }
    dl_iterate_phdr(phdr_cb, NULL);
    void *warm[4];
    backtrace(warm, 4);
    unsetenv("LD_PRELOAD");
    iter_start = now_ns();
    char line[256];
    int n = snprintf(line, sizeof line, "START %lld %d lat_us=%ld\n", iter_start, pid, lat_us);
    logline(line, n);
    guard = 0;
    ready = 1;
}

// The next definition of a wrapped call, looked up on first use. Threads that
// race to it store the same pointer.
#define REAL(ret, name, ...) \
    static ret (*next)(__VA_ARGS__); \
    ret (*real)(__VA_ARGS__) = __atomic_load_n(&next, __ATOMIC_RELAXED); \
    if (!real) { \
        real = dlsym(RTLD_NEXT, name); \
        __atomic_store_n(&next, real, __ATOMIC_RELAXED); \
    }

static void fd_opened(int fd, int label) {
    if (fd < 0 || fd >= MAXFD) return;
    fdlabel[fd] = label; fdwritten[fd] = 0; fdread[fd] = 0; fdentries[fd] = 0; fdbytes[fd] = 0;
}

static int open_common(int dirfd, const char *path, int flags, mode_t mode, const char *sym) {
    REAL(int, "openat", int, const char *, int, ...);
    (void)sym;
    int label = classify(dirfd, path);
    if (label) charge(label, "open", 1, -1, path);
    int fd = real(dirfd, path, flags, mode);
    if (fd >= 0 && !guard) fd_opened(fd, label);
    return fd;
}

// O_TMPFILE holds O_DIRECTORY's bit, so it is matched whole: an open of a
// folder passes no mode.
static mode_t va_mode(int flags, va_list ap) {
    int takes_mode = (flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE;
    return takes_mode ? (mode_t)va_arg(ap, int) : 0;
}

int open(const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = va_mode(flags, ap); va_end(ap); return open_common(AT_FDCWD, path, flags, m, "open"); }
int open64(const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = va_mode(flags, ap); va_end(ap); return open_common(AT_FDCWD, path, flags, m, "open64"); }
int openat(int d, const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = va_mode(flags, ap); va_end(ap); return open_common(d, path, flags, m, "openat"); }
int openat64(int d, const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = va_mode(flags, ap); va_end(ap); return open_common(d, path, flags, m, "openat64"); }

int statx(int d, const char *path, int flags, unsigned int mask, struct statx *buf) {
    REAL(int, "statx", int, const char *, int, unsigned int, struct statx *);
    int label = classify(d, path);
    if (label) charge(label, "stat", 1, d, path);
    return real(d, path, flags, mask, buf);
}
int stat(const char *path, struct stat *buf) {
    REAL(int, "stat", const char *, struct stat *);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "stat", 1, -1, path);
    return real(path, buf);
}
int lstat(const char *path, struct stat *buf) {
    REAL(int, "lstat", const char *, struct stat *);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "stat", 1, -1, path);
    return real(path, buf);
}
int stat64(const char *path, struct stat64 *buf) {
    REAL(int, "stat64", const char *, struct stat64 *);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "stat", 1, -1, path);
    return real(path, buf);
}
int lstat64(const char *path, struct stat64 *buf) {
    REAL(int, "lstat64", const char *, struct stat64 *);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "stat", 1, -1, path);
    return real(path, buf);
}
int fstat(int fd, struct stat *buf) {
    REAL(int, "fstat", int, struct stat *);
    int label = classify(fd, ""); if (label) charge(label, "stat", 1, fd, "-");
    return real(fd, buf);
}
int fstat64(int fd, struct stat64 *buf) {
    REAL(int, "fstat64", int, struct stat64 *);
    int label = classify(fd, ""); if (label) charge(label, "stat", 1, fd, "-");
    return real(fd, buf);
}
int fstatat(int d, const char *path, struct stat *buf, int flags) {
    REAL(int, "fstatat", int, const char *, struct stat *, int);
    int label = classify(d, path); if (label) charge(label, "stat", 1, d, path);
    return real(d, path, buf, flags);
}
int fstatat64(int d, const char *path, struct stat64 *buf, int flags) {
    REAL(int, "fstatat64", int, const char *, struct stat64 *, int);
    int label = classify(d, path); if (label) charge(label, "stat", 1, d, path);
    return real(d, path, buf, flags);
}
int access(const char *path, int mode) {
    REAL(int, "access", const char *, int);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "stat", 1, -1, path);
    return real(path, mode);
}
char *realpath(const char *path, char *resolved) {
    REAL(char *, "realpath", const char *, char *);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "realpath", 1, -1, path);
    return real(path, resolved);
}
ssize_t readlink(const char *path, char *buf, size_t n) {
    REAL(ssize_t, "readlink", const char *, char *, size_t);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "readlink", 1, -1, path);
    return real(path, buf, n);
}

DIR *opendir(const char *path) {
    REAL(DIR *, "opendir", const char *);
    int label = classify(AT_FDCWD, path);
    if (label) charge(label, "opendir", 1, -1, path);
    DIR *d = real(path);
    if (d && !guard) fd_opened(dirfd(d), label);
    return d;
}
DIR *fdopendir(int fd) {
    REAL(DIR *, "fdopendir", int);
    return real(fd);
}
static void count_entry(DIR *d) {
    if (guard || !d) return;
    int fd = dirfd(d);
    if (fd < 0 || fd >= MAXFD || !fdlabel[fd]) return;
    if (fdentries[fd]++ % 128 == 127) charge(fdlabel[fd], "readdir", 1, fd, "-");
}
struct dirent *readdir(DIR *d) { REAL(struct dirent *, "readdir", DIR *); count_entry(d); return real(d); }
struct dirent64 *readdir64(DIR *d) { REAL(struct dirent64 *, "readdir64", DIR *); count_entry(d); return real(d); }
int closedir(DIR *d) {
    REAL(int, "closedir", DIR *);
    if (d && !guard) { int fd = dirfd(d); if (fd >= 0 && fd < MAXFD) fdlabel[fd] = 0; }
    return real(d);
}

static void on_read(int fd, ssize_t got) {
    if (guard || fd < 0 || fd >= MAXFD || !fdlabel[fd] || got < 0) return;
    int units = 0;
    if (!fdread[fd]) { fdread[fd] = 1; units = 1; }
    unsigned long long before = fdbytes[fd] >> 20;
    fdbytes[fd] += (unsigned long long)got;
    units += (int)((fdbytes[fd] >> 20) - before);
    if (units) charge(fdlabel[fd], "read", units, fd, "-");
}
ssize_t read(int fd, void *buf, size_t n) { REAL(ssize_t, "read", int, void *, size_t); ssize_t r = real(fd, buf, n); on_read(fd, r); return r; }
ssize_t pread(int fd, void *buf, size_t n, off_t o) { REAL(ssize_t, "pread", int, void *, size_t, off_t); ssize_t r = real(fd, buf, n, o); on_read(fd, r); return r; }
ssize_t pread64(int fd, void *buf, size_t n, off64_t o) { REAL(ssize_t, "pread64", int, void *, size_t, off64_t); ssize_t r = real(fd, buf, n, o); on_read(fd, r); return r; }
ssize_t readv(int fd, const struct iovec *v, int c) { REAL(ssize_t, "readv", int, const struct iovec *, int); ssize_t r = real(fd, v, c); on_read(fd, r); return r; }

static void on_write(int fd) { if (!guard && fd >= 0 && fd < MAXFD && fdlabel[fd]) fdwritten[fd] = 1; }
ssize_t write(int fd, const void *buf, size_t n) { if (!r_write) r_write = dlsym(RTLD_NEXT, "write"); on_write(fd); return r_write(fd, buf, n); }
ssize_t pwrite(int fd, const void *buf, size_t n, off_t o) { REAL(ssize_t, "pwrite", int, const void *, size_t, off_t); on_write(fd); return real(fd, buf, n, o); }
ssize_t pwrite64(int fd, const void *buf, size_t n, off64_t o) { REAL(ssize_t, "pwrite64", int, const void *, size_t, off64_t); on_write(fd); return real(fd, buf, n, o); }
ssize_t writev(int fd, const struct iovec *v, int c) { REAL(ssize_t, "writev", int, const struct iovec *, int); on_write(fd); return real(fd, v, c); }

int fsync(int fd) { REAL(int, "fsync", int); if (!guard && fd >= 0 && fd < MAXFD && fdlabel[fd]) charge(fdlabel[fd], "fsync", 2, fd, "-"); return real(fd); }
int fdatasync(int fd) { REAL(int, "fdatasync", int); if (!guard && fd >= 0 && fd < MAXFD && fdlabel[fd]) charge(fdlabel[fd], "fsync", 2, fd, "-"); return real(fd); }
int flock(int fd, int op) { REAL(int, "flock", int, int); if (!guard && fd >= 0 && fd < MAXFD && fdlabel[fd] && !(op & LOCK_UN)) charge(fdlabel[fd], "flock", 1, fd, "-"); return real(fd, op); }
int close(int fd) {
    REAL(int, "close", int);
    if (!guard && fd >= 0 && fd < MAXFD && fdlabel[fd]) {
        if (fdwritten[fd]) charge(fdlabel[fd], "close-flush", 1, fd, "-");
        fdlabel[fd] = 0;
    }
    return real(fd);
}

#define PATHOP1(name, op, ...) \
    int label = classify(AT_FDCWD, path); if (label) charge(label, op, 1, -1, path)
int rename(const char *from, const char *to) {
    REAL(int, "rename", const char *, const char *);
    int label = classify(AT_FDCWD, from);
    if (!label) label = classify(AT_FDCWD, to);
    if (label) charge(label, "rename", 1, -1, from);
    return real(from, to);
}
int renameat(int fd1, const char *from, int fd2, const char *to) {
    REAL(int, "renameat", int, const char *, int, const char *);
    int label = classify(fd1, from);
    if (!label) label = classify(fd2, to);
    if (label) charge(label, "rename", 1, fd1, from);
    return real(fd1, from, fd2, to);
}
int renameat2(int fd1, const char *from, int fd2, const char *to, unsigned int fl) {
    REAL(int, "renameat2", int, const char *, int, const char *, unsigned int);
    int label = classify(fd1, from);
    if (!label) label = classify(fd2, to);
    if (label) charge(label, "rename", 1, fd1, from);
    return real(fd1, from, fd2, to, fl);
}
int unlink(const char *path) { REAL(int, "unlink", const char *); PATHOP1(unlink, "unlink"); return real(path); }
int unlinkat(int d, const char *path, int fl) { REAL(int, "unlinkat", int, const char *, int); int label = classify(d, path); if (label) charge(label, "unlink", 1, d, path); return real(d, path, fl); }
int mkdir(const char *path, mode_t m) { REAL(int, "mkdir", const char *, mode_t); PATHOP1(mkdir, "mkdir"); return real(path, m); }
int mkdirat(int d, const char *path, mode_t m) { REAL(int, "mkdirat", int, const char *, mode_t); int label = classify(d, path); if (label) charge(label, "mkdir", 1, d, path); return real(d, path, m); }
int rmdir(const char *path) { REAL(int, "rmdir", const char *); PATHOP1(rmdir, "rmdir"); return real(path); }
int inotify_add_watch(int fd, const char *path, uint32_t mask) {
    REAL(int, "inotify_add_watch", int, const char *, uint32_t);
    int label = classify(AT_FDCWD, path); if (label) charge(label, "watch", 1, -1, path);
    return real(fd, path, mask);
}

// Close the main thread's pass that began at iter_start, logging it when it
// made a counted call or ran long.
static void end_pass(void) {
    long long t = now_ns();
    long long busy = t - iter_start;
    if (iter_first || iter_units > 0 || busy >= 8000000LL) {
        char line[256];
        int k = snprintf(line, sizeof line, "ITER %lld %lld %lld %lld %lld%s\n", iter_start, t, busy,
                         iter_units, iter_ops, iter_first ? " startup" : "");
        logline(line, k);
    }
    iter_first = 0;
    iter_units = 0;
    iter_ops = 0;
}

// What the main thread does after its last poll, on its way out, is a pass too.
__attribute__((destructor)) static void fini(void) {
    if (ready && is_main()) end_pass();
}

int poll(struct pollfd *fds, nfds_t n, int timeout) {
    REAL(int, "poll", struct pollfd *, nfds_t, int);
    if (ready && n >= 2 && is_main()) {
        end_pass();
        int r = real(fds, n, timeout);
        iter_start = now_ns();
        return r;
    }
    return real(fds, n, timeout);
}
