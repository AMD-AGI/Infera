/* Tests UMBP_VMM_OWN_GPUS in instr/umbp_vmm_pool.c (run by run_shim_tests.sh with a fake KFD topology: GPUs with render
 * minors 128, 136, 144; argv[1] = "on": UMBP_VMM_OWN_GPUS=visible, HIP_VISIBLE_DEVICES=1,2; "off": the variable unset). */
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int open_errno(int at, const char *path)
{
    errno = 0;
    int fd = at ? openat(AT_FDCWD, path, O_RDWR | O_CLOEXEC) : open(path, O_RDWR | O_CLOEXEC);
    int e = fd < 0 ? errno : 0;
    if (fd >= 0)
        close(fd);
    return e;
}

int main(int argc, char **argv)
{
    int on = argc > 1 && !strcmp(argv[1], "on");
    const char *hvd = getenv("HIP_VISIBLE_DEVICES"), *rvd = getenv("ROCR_VISIBLE_DEVICES");
    for (int at = 0; at < 2; at++) {
        int e128 = open_errno(at, "/dev/dri/renderD128"), e136 = open_errno(at, "/dev/dri/renderD136"),
            e144 = open_errno(at, "/dev/dri/renderD144");
        printf("%s %s: renderD128 errno %d, renderD136 errno %d, renderD144 errno %d, HIP_VISIBLE_DEVICES=%s ROCR=%s\n",
               on ? "on" : "off", at ? "openat" : "open", e128, e136, e144, hvd ? hvd : "-", rvd ? rvd : "-");
        assert(on ? e128 == EPERM : e128 != EPERM);
        assert(e136 != EPERM && e144 != EPERM);
    }
    if (on)
        assert(hvd && !strcmp(hvd, "0,1") && !rvd && !strcmp(getenv("CUDA_VISIBLE_DEVICES"), "0,1") &&
               !strcmp(getenv("UMBP_VMM_OWN_GPUS"), "1,2"));
    else
        assert(hvd && !strcmp(hvd, "1,2") && rvd);
    /* an ordinary file with O_CREAT (the variadic mode argument) still works */
    char path[] = "/tmp/own_gpus_testXXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    unlink(path);
    fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0);
    close(fd);
    unlink(path);
    printf("own GPUs test (%s) ok\n", on ? "on" : "off");
    return 0;
}
