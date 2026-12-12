#define _GNU_SOURCE
// two-process test of hip_gem_alloc v2 IPC handles: `ipc_test export <file>` (run with HIP_VISIBLE_DEVICES=<one gpu>)
// allocates a GEM buffer, fills it with 0x5a, writes the handle to <file> and waits; `ipc_test open <file> <expect_dev>`
// (all GPUs visible, selects device 0 like the shared UMBP server would for the exporter's index 0) opens it and checks
// the recorded device and the content.
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dlfcn.h>
typedef void *(*alloc_fn)(ssize_t, int, hipStream_t);
int main(int argc, char **argv) {
    size_t n = 64ul << 20;
    if (argc >= 3 && !strcmp(argv[1], "export")) {
        hipSetDevice(0);
        alloc_fn hip_gem_alloc = (alloc_fn)dlsym(RTLD_DEFAULT, "hip_gem_alloc");
        if (!hip_gem_alloc) { puts("hip_gem_alloc not preloaded"); return 1; }
        void *p = hip_gem_alloc(n, 0, NULL);
        if (!p) { puts("alloc failed"); return 1; }
        hipMemset(p, 0x5a, n); hipDeviceSynchronize();
        hipIpcMemHandle_t h; hipError_t e = hipIpcGetMemHandle(&h, p);
        FILE *f = fopen(argv[2], "wb"); fwrite(&h, sizeof h, 1, f); fclose(f);
        printf("export: %s\n", hipGetErrorString(e)); fflush(stdout);
        sleep(20); return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "open")) {
        hipIpcMemHandle_t h; FILE *f = fopen(argv[2], "rb"); fread(&h, sizeof h, 1, f); fclose(f);
        hipSetDevice(0);
        void *p = NULL; hipError_t e = hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess);
        hipPointerAttribute_t a; memset(&a, 0, sizeof a); hipPointerGetAttributes(&a, p);
        hipSetDevice(a.device); /* UMBP: copy on the device hipPointerGetAttributes reports */
        unsigned char *b = malloc(n); hipMemcpy(b, p, n, hipMemcpyDeviceToHost);
        size_t bad = 0; for (size_t i = 0; i < n; i++) bad += b[i] != 0x5a;
        printf("open: %s device=%d expect=%s bad_bytes=%zu\n", hipGetErrorString(e), a.device, argv[3], bad);
        /* copy issued from ANOTHER device (1), as some UMBP server paths do: needs access granted there too */
        hipSetDevice(1); memset(b, 0, n); void *d1 = NULL; hipMalloc(&d1, n);
        hipError_t e2 = hipMemcpy(d1, p, n, hipMemcpyDeviceToDevice); hipDeviceSynchronize();
        hipMemcpy(b, d1, n, hipMemcpyDeviceToHost); bad = 0; for (size_t i = 0; i < n; i++) bad += b[i] != 0x5a;
        printf("copy from device 1: %s bad_bytes=%zu\n", hipGetErrorString(e2), bad);
        hipIpcCloseMemHandle(p); return 0;
    }
    return 2;
}
