#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <unistd.h>
__global__ void sum(const unsigned char *p, size_t n, unsigned long long *out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; unsigned long long s = 0;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) s += p[i];
    atomicAdd(out, s);
}
typedef void *(*alloc_fn)(ssize_t, int, hipStream_t);
int main(int argc, char **argv) {
    size_t n = 64ul << 20;
    if (!strcmp(argv[1], "export")) {
        hipSetDevice(0); alloc_fn a = (alloc_fn)dlsym(RTLD_DEFAULT, "hip_gem_alloc");
        void *p = a(n, 0, NULL); hipMemset(p, 1, n); hipDeviceSynchronize();
        hipIpcMemHandle_t h; hipIpcGetMemHandle(&h, p); FILE *f = fopen(argv[2], "wb"); fwrite(&h, sizeof h, 1, f); fclose(f);
        puts("export ok"); fflush(stdout); sleep(25); return 0;
    }
    hipIpcMemHandle_t h; FILE *f = fopen(argv[2], "rb"); fread(&h, sizeof h, 1, f); fclose(f);
    hipSetDevice(0); void *p = NULL; hipError_t e = hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess);
    int kd = atoi(argv[3]); hipSetDevice(kd);   /* kernel on device kd reads the imported buffer */
    unsigned long long *o; hipMalloc(&o, 8); hipMemset(o, 0, 8);
    hipLaunchKernelGGL(sum, dim3(256), dim3(256), 0, 0, (const unsigned char *)p, n, o);
    hipError_t e2 = hipDeviceSynchronize(); unsigned long long r = 0; hipMemcpy(&r, o, 8, hipMemcpyDeviceToHost);
    printf("open %s, kernel on device %d: %s sum=%llu (want %zu)\n", hipGetErrorString(e), kd, hipGetErrorString(e2), r, n);
    return 0;
}
