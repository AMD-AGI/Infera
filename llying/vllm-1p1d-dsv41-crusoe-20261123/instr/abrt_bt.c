// abrt_bt.c: native backtrace on SIGABRT / SIGSEGV / SIGBUS for the decode workers (HANDOFF 12).
//
// E3 run 4 (11-27 06:11): with DEBUG_HIP_GRAPH_CLASSIC_PATH=1 a decode worker died in CUDAGraph.replay with glibc's
// "free(): corrupted unsorted chunks"; Python's faulthandler only shows Python frames and core_pattern pipes cores to the
// host's apport. Loaded with LD_PRELOAD, this installs a handler (on an alternate stack) that writes the signal, the native
// frames (backtrace_symbols_fd) and the mappings of libamdhip64 / libhsa-runtime64 / librccl / libc to stderr and to
// $ABRT_BT_DIR/abrt-<pid>.txt, then restores the default action and re-raises. Python's faulthandler, installed later,
// keeps this handler as its previous one and chains to it after its own dump.
//   gcc -O2 -shared -fPIC -o abrt_bt.so abrt_bt.c
#define _GNU_SOURCE
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char alt_stack[1 << 16];

static void put(int fd, const char *s) {
    if (fd >= 0) (void)!write(fd, s, strlen(s));
}

static void dump_maps(int fd) {
    int m = open("/proc/self/maps", O_RDONLY);
    if (m < 0) return;
    static char buf[1 << 20];
    ssize_t n = read(m, buf, sizeof buf - 1);
    close(m);
    if (n <= 0) return;
    buf[n] = 0;
    for (char *line = buf, *end; line && *line; line = end ? end + 1 : NULL) {
        end = strchr(line, '\n');
        if (end) *end = 0;
        if (strstr(line, "libamdhip64") || strstr(line, "libhsa-runtime64") || strstr(line, "librccl") ||
            strstr(line, "libc.so") || strstr(line, "hip_gem_alloc") || strstr(line, "libtorch_hip")) {
            put(fd, line);
            put(fd, "\n");
        }
    }
}

static void handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    void *frames[96];
    int n = backtrace(frames, 96);
    char head[256];
    snprintf(head, sizeof head, "\n[abrt_bt] pid %d tid %ld signal %d (%s) addr %p, %d native frames:\n", getpid(),
             (long)gettid(), sig, strsignal(sig), si ? si->si_addr : NULL, n);
    int fd = -1;
    const char *dir = getenv("ABRT_BT_DIR");
    if (dir) {
        char path[512];
        snprintf(path, sizeof path, "%s/abrt-%d.txt", dir, getpid());
        fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    }
    put(2, head);
    backtrace_symbols_fd(frames, n, 2);
    if (fd >= 0) {
        put(fd, head);
        backtrace_symbols_fd(frames, n, fd);
        put(fd, "[abrt_bt] maps:\n");
        dump_maps(fd);
        close(fd);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

__attribute__((constructor)) static void abrt_bt_init(void) {
    void *warm[2];
    backtrace(warm, 2);  // load libgcc_s now, not inside the handler
    stack_t ss = {.ss_sp = alt_stack, .ss_size = sizeof alt_stack, .ss_flags = 0};
    sigaltstack(&ss, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGABRT, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}
