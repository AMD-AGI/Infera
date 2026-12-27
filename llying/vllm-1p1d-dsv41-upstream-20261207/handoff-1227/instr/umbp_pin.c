// umbp_pin.so (12-12, after X/013): LD_PRELOAD for umbp_standalone_server. Long-term pins every large hipHostRegister
// range (the UMBP_POOL=register DRAM pool) through io_uring fixed buffers before HIP registers it.
//
// Why: a register pool is ordinary anonymous memory that KFD tracks as userptr (HMM, not pinned). When the node runs low
// on free memory, kcompactd / direct compaction migrates those pages; every migration fires the MMU notifier and KFD
// evicts the server's GPU queues until the whole range is revalidated. X/013 (4 x 420 GB register pools, NUMA-bound):
// the two NUMA-0 servers (p0, p1; node 0 had 7-14 GB free next to 194 GB of inactive page cache) accumulated 430-450 s
// of KFD eviction, MORI transfers timed out ("transfers are refused while 4 timed-out transfer(s) are still blocked"),
// and prefill saw UMBP as unavailable for minutes (external hit 0 %); the NUMA-1 servers, with 96 GB free, had none.
// Linux 6.8 compaction skips anonymous pages whose refcount exceeds their mapcount (isolate_migratepages_block: "Migration
// will fail if an anonymous page is pinned"), and khugepaged does not collapse them, so pinned pool pages are never
// migrated and the notifier never fires. io_uring_register(IORING_REGISTER_BUFFERS) pins with FOLL_LONGTERM, needs no
// privilege (RLIMIT_MEMLOCK is unlimited in the container) and, unlike ibv_reg_mr, takes no NIC MR / page-table entries.
// The rings stay open for the life of the process (the pin is dropped when it exits).
// Build (in the image, gcc present): gcc -shared -fPIC -O2 -o umbp_pin.so umbp_pin.c -ldl
// Unit test 12-12 on v3-024 (in the running X/013 container): 3 GiB anon + hipHostRegister -> VmPin 3072 MiB in 0.3 s,
// H2D/D2H through the registered range correct; UMBP_PIN=0 -> VmPin 0 (pass-through).
//
// Env: UMBP_PIN (1; 0 = pass through), UMBP_PIN_MIN_GB (1: smaller ranges are passed through unpinned).
// A pin failure is logged and the range is registered unpinned (the old behaviour), never fatal.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

typedef int (*reg_fn)(void *, size_t, unsigned int);

#define PIN_CHUNK (1ul << 30)  // io_uring limits one fixed buffer to 1 GiB
#define MAX_BUFS 16384         // IORING_MAX_REG_BUFFERS

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static long vm_pin_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long kb = -1;
    if (!f) return -1;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "VmPin:", 6)) kb = strtol(line + 6, NULL, 10);
    fclose(f);
    return kb;
}

// Pins [p, p + size) in rings of up to MAX_BUFS x 1 GiB buffers. Returns the number of bytes pinned.
static size_t pin_range(char *p, size_t size) {
    size_t done = 0;
    while (done < size) {
        size_t left = size - done, n = (left + PIN_CHUNK - 1) / PIN_CHUNK;
        if (n > MAX_BUFS) n = MAX_BUFS;
        struct iovec *iov = calloc(n, sizeof *iov);
        struct io_uring_params par;
        size_t i, bytes = 0;
        int fd, r;
        if (!iov) return done;
        for (i = 0; i < n; i++) {
            size_t len = left - bytes < PIN_CHUNK ? left - bytes : PIN_CHUNK;
            iov[i].iov_base = p + done + bytes;
            iov[i].iov_len = len;
            bytes += len;
        }
        memset(&par, 0, sizeof par);
        fd = syscall(__NR_io_uring_setup, 1, &par);
        if (fd < 0) {
            fprintf(stderr, "[umbp_pin] io_uring_setup failed: %s\n", strerror(errno));
            free(iov);
            return done;
        }
        r = syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, iov, (unsigned)n);
        free(iov);
        if (r < 0) {
            fprintf(stderr, "[umbp_pin] IORING_REGISTER_BUFFERS of %zu bytes at %p failed: %s\n", bytes,
                    (void *)(p + done), strerror(errno));
            close(fd);
            return done;
        }
        done += bytes;  // fd stays open: closing it would drop the pin
    }
    return done;
}

int hipHostRegister(void *p, size_t size, unsigned int flags) {
    static reg_fn real;
    const char *on = getenv("UMBP_PIN"), *min_gb = getenv("UMBP_PIN_MIN_GB");
    if (!real) {
        real = (reg_fn)dlvsym(RTLD_NEXT, "hipHostRegister", "hip_4.2");
        if (!real) real = (reg_fn)dlsym(RTLD_NEXT, "hipHostRegister");
        if (!real) {
            fprintf(stderr, "[umbp_pin] no next hipHostRegister\n");
            return 1;  // hipErrorInvalidValue
        }
    }
    if ((!on || strcmp(on, "0")) && size >= (size_t)(min_gb ? atof(min_gb) : 1.0) * PIN_CHUNK) {
        double t = now_s();
        size_t pinned = pin_range((char *)p, size);
        fprintf(stderr, "[umbp_pin] pid %d: pinned %zu of %zu MiB at %p in %.1f s (io_uring fixed buffers); VmPin %ld MiB\n",
                getpid(), pinned >> 20, size >> 20, p, now_s() - t, vm_pin_kb() >> 10);
    }
    return real(p, size, flags);
}
