#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <linux/io_uring.h>
#include <sys/uio.h>
#include <errno.h>
int main(){
  size_t sz = 4ul<<30;
  char *p = mmap(0, sz, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE, -1, 0);
  struct io_uring_params par; memset(&par,0,sizeof par);
  int fd = syscall(__NR_io_uring_setup, 4, &par);
  printf("io_uring_setup fd=%d errno=%d\n", fd, fd<0?errno:0);
  if (fd >= 0) {
    struct iovec iov[4]; for(int i=0;i<4;i++){iov[i].iov_base=p+((size_t)i<<30); iov[i].iov_len=1ul<<30;}
    int r = syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, iov, 4);
    printf("register r=%d errno=%d\n", r, r<0?errno:0);
  }
  char b[256]; snprintf(b,sizeof b,"grep -E 'VmPin|VmLck' /proc/%d/status",getpid()); system(b);
  return 0;
}
