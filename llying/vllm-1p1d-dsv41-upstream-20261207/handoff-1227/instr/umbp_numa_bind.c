/* LD_PRELOAD shim for the UMBP standalone server: bind the whole process to ONE NUMA node before main() runs, like
 * `numactl --membind=N --cpunodebind=N` (12-11, X/012: four register pools of 419 GiB, unbound, filled NUMA node 0 to
 * 4 GiB free; the Engram host table, which must sit on node 0, then failed vLLM's 5 % node reserve check).
 *
 * UMBP's register pool is one anonymous mmap faulted in by the server and registered with hipHostRegister (KFD userptr):
 * its pages come from the faulting task's memory policy, so a process-wide MPOL_BIND set here (inherited by every thread
 * the server creates later) puts the whole pool on node N. No libnuma: set_mempolicy / sched_setaffinity via glibc only,
 * and no strtol (glibc >= 2.38 redirects it to __isoc23_strtol), so a build on any host loads in the image (GLIBC <= 2.6).
 *   UMBP_NUMA_BIND_NODE=N       the node (unset or empty: the shim does nothing -- the original behaviour)
 *   UMBP_NUMA_BIND_MODE=bind    MPOL_BIND (default; allocation never spills to another node)
 *                    preferred  MPOL_PREFERRED (node N first, other nodes when N is full)
 *                    interleave MPOL_INTERLEAVE over the node LIST in UMBP_NUMA_BIND_NODE (e.g. "0,1" or "0-1"; 12-12, one
 *                               DP8 prefill instance with one pool larger than a NUMA node); no CPU affinity change
 *   UMBP_NUMA_BIND_CPUS=1       also restrict the CPU affinity to node N's CPUs (default 1; 0: memory only). The new mask
 *                               is node N's cpulist AND the current mask (a container cpuset is honoured); empty: unchanged.
 * Every step logs one "[umbp_numa_bind]" line on stderr (the server's log, umbp-p<i>.log); a failure leaves the process
 * unbound and says so.
 *   gcc -shared -fPIC -O2 -o umbp_numa_bind.so umbp_numa_bind.c
 * 12-12 unit test (v3-024, in the image): interleave 0,1 -> 8 GiB touched = N0 4.00 / N1 4.00 GiB; bind 1 -> N1 8.00 GiB.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MPOL_PREFERRED_ 1
#define MPOL_BIND_ 2
#define MPOL_INTERLEAVE_ 3
#define MAX_NODES 1024

/* decimal number at s (no sign); *end = first byte after it (== s: none) */
static long parse_ulong(const char *s, const char **end)
{
    long v = 0;
    const char *p = s;
    while (*p >= '0' && *p <= '9' && v < (1L << 40))
        v = v * 10 + (*p++ - '0');
    *end = p;
    return v;
}

static void parse_cpulist(const char *s, cpu_set_t *set)
{
    CPU_ZERO(set);
    while (*s && *s != '\n') {
        const char *end;
        long a = parse_ulong(s, &end), b;
        if (end == s)
            break;
        b = a;
        if (*end == '-') {
            s = end + 1;
            b = parse_ulong(s, &end);
        }
        for (long c = a; c <= b && c < CPU_SETSIZE; c++)
            if (c >= 0)
                CPU_SET((int)c, set);
        s = (*end == ',') ? end + 1 : end;
    }
}

__attribute__((constructor)) static void umbp_numa_bind(void)
{
    const char *v = getenv("UMBP_NUMA_BIND_NODE");
    if (!v || !*v)
        return;
    const char *end;
    const char *m0 = getenv("UMBP_NUMA_BIND_MODE");
    if (m0 && strcmp(m0, "interleave") == 0) {
        unsigned long imask[MAX_NODES / (8 * sizeof(unsigned long))];
        cpu_set_t nodes;
        int n = 0;
        memset(imask, 0, sizeof(imask));
        parse_cpulist(v, &nodes); /* same list syntax */
        for (int i = 0; i < MAX_NODES && i < CPU_SETSIZE; i++)
            if (CPU_ISSET(i, &nodes)) {
                imask[i / (8 * sizeof(unsigned long))] |= 1UL << (i % (8 * sizeof(unsigned long)));
                n++;
            }
        if (n == 0 || syscall(SYS_set_mempolicy, MPOL_INTERLEAVE_, imask, (unsigned long)MAX_NODES + 1) != 0) {
            fprintf(stderr, "[umbp_numa_bind] pid %d: MPOL_INTERLEAVE over '%s' failed: %s; memory left unbound\n", getpid(), v,
                    n ? strerror(errno) : "empty node list");
            return;
        }
        fprintf(stderr, "[umbp_numa_bind] pid %d: memory MPOL_INTERLEAVE over nodes %s (%d nodes), CPU affinity unchanged\n",
                getpid(), v, n);
        return;
    }
    long node = parse_ulong(v, &end);
    if (end == v || *end || node >= MAX_NODES) {
        fprintf(stderr, "[umbp_numa_bind] pid %d: bad UMBP_NUMA_BIND_NODE '%s'; left unbound\n", getpid(), v);
        return;
    }
    const char *m = getenv("UMBP_NUMA_BIND_MODE");
    int preferred = m && strcmp(m, "preferred") == 0;
    unsigned long mask[MAX_NODES / (8 * sizeof(unsigned long))];
    memset(mask, 0, sizeof(mask));
    mask[node / (8 * sizeof(unsigned long))] |= 1UL << (node % (8 * sizeof(unsigned long)));
    if (syscall(SYS_set_mempolicy, preferred ? MPOL_PREFERRED_ : MPOL_BIND_, mask, (unsigned long)MAX_NODES + 1) != 0) {
        fprintf(stderr, "[umbp_numa_bind] pid %d: set_mempolicy(%s, node %ld) failed: %s; memory left unbound\n", getpid(),
                preferred ? "MPOL_PREFERRED" : "MPOL_BIND", node, strerror(errno));
        return;
    }
    char cpus_txt[192] = "unchanged";
    const char *c = getenv("UMBP_NUMA_BIND_CPUS");
    if (!c || strcmp(c, "0") != 0) {
        char path[96], buf[4096];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%ld/cpulist", node);
        FILE *f = fopen(path, "r");
        if (f && fgets(buf, sizeof(buf), f)) {
            cpu_set_t want, cur;
            parse_cpulist(buf, &want);
            if (sched_getaffinity(0, sizeof(cur), &cur) == 0)
                CPU_AND(&want, &want, &cur);
            int n = CPU_COUNT(&want);
            if (n > 0 && sched_setaffinity(0, sizeof(want), &want) == 0)
                snprintf(cpus_txt, sizeof(cpus_txt), "%d CPUs of node %ld", n, node);
            else
                snprintf(cpus_txt, sizeof(cpus_txt), "unchanged (%s)", n > 0 ? strerror(errno) : "no allowed CPU on node");
        } else {
            snprintf(cpus_txt, sizeof(cpus_txt), "unchanged (no %s)", path);
        }
        if (f)
            fclose(f);
    }
    fprintf(stderr, "[umbp_numa_bind] pid %d: memory %s node %ld, CPU affinity %s\n", getpid(),
            preferred ? "MPOL_PREFERRED" : "MPOL_BIND", node, cpus_txt);
}
