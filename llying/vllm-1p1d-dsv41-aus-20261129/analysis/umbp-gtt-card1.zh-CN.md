# 4 个 UMBP 池的 GTT 全部记在首卡：原因、真正的上限、修复方案（crusoe，12-10）

范围：只读分析，没有提交作业，也没有改任何脚本。数据来自 cr-X-036（1803）、cr-X-037、cr-X-038 三次运行；代码来自
`w/instr/umbp_vmm_pool.c`、`w/instr/engram_xleg.py`、`src/img-8a13616/vllm/.../engram_host_table.py`，以及本机
`/tmp/trackB-clr/` 下的 CLR 快照（`hip_vm.cpp`、`rocdevice.cpp`、`rocmemory.cpp`）。这份快照的版本未必与容器里的完全一致。
ROCr、libhsakmt 和 amdgpu/KFD 的源码本机没有，相关结论按上游代码推断，文中标为「上游」，并已用 telemetry 交叉验证。

> 命名：crusoe 的 `gtt=` 列按 `/sys/class/drm/card*` 的字典序排列：card0、card16、card24、card32、card40、card48、card56、card8
> （`w/scripts/host_telemetry.sh:38`）。按 PCI 地址推断，对应 GPU0、2、3、4、5、6、7、1。下文的「首卡」就是 **card0 =
> 0002:00:01.0 = GPU0**，即 `gtt=` 的第 1 列。AUS 文档里叫它 card1，指的是同一个角色。

## 0. 结论

1. **首卡上记的是什么：** 本节点所有进程通过 `hipMemCreate`（host / HostNuma）创建的 HIP VMM 主机内存，**创建记账都落在
   KFD 拓扑里的第一张 GPU（首卡）上**。物理页也取自首卡所在的 NUMA node 0。具体包括 4 个 UMBP 池、
   Engram 的 2 张表（共 188.8 GiB，xleg 只建一份）和 8 个 rank 的 UvaBuffer（每个 4 GiB）。
   `HIP_VISIBLE_DEVICES`、`hipSetDevice`、`location.id`（NUMA 号）、`UMBP_VMM_NUMA=interleave` 都改不了这一点。
   AUS 上实测，`ROCR_VISIBLE_DEVICES` 也改不了。
   `hipMemSetAccess` 映射到的其他卡，各自会再记一份 **import 账**。这份账不占物理内存，但计入那张卡自己的 GTT。
2. **真正的上限很可能是全节点共享的，而不是每张卡各自的：** 本节点有三个数恰好相等，都约等于 MemTotal/2 = 1,375.9 GiB：
   每卡 `gtt_total`、TTM 的 `pages_limit`、KFD 的全局 `max_ttm_mem_limit`。另外，node 0 的物理内存也大约是这个量。
   所以只把记账从首卡挪到各实例自己的卡，**全节点 VMM 主机内存的总量仍然被约 1,376 GiB 卡住**：
   4 × 池 + 188.8 + 32 ≤ 1,376，得出每个池最多约 289 GiB ≈ **310 GB**，与观察到的「约 290」一致。
   要放下 4 × 360/480 GB，池必须改走**不计入 KFD TTM 额度的路径**，即 `UMBP_HUGEPAGES=1`（hugetlb + userptr，见 §4A）。
3. **cr-X-038 中 3 个 prefill 卡在启动阶段，不是 GPU 挂死，而是 engram_xleg 在等待：**
   node 0 被池占满后，Engram 建表触发了 vLLM 的 NUMA 预留检查而失败，创建方（p1）回退到 /dev/shm。
   但它已经起了 xleg 服务，其余 3 个实例的 rank0 就在 `_serve_one` 里等一张永远不会就绪的表，最长等 1,800 s（§3）。
4. **修复建议：**
   * 要加大池：走 §4A 的 hugepages 路径。
   * 要做 NUMA / 每卡均衡（容量不增加）：给 `umbp_vmm_pool.c` 加 §4B 的 `UMBP_VMM_OWN_GPUS` 补丁，在 UMBP server 进程里屏蔽其他卡的 render 节点。
   * 先用 §4C 的诊断确认上限是全局的还是每卡的。
   * engram_xleg 的回退 bug 按 §4E 修。

## 1. 证据：telemetry 拆账

UMBP 池的大小：200 GB = 190,734 MiB = 186.26 GiB；360 GB = 335.28 GiB；480 GB = 447.04 GiB（`umbp-p*.log` 的 `[umbp_vmm_pool] pool of N MiB`）。
Engram：2 × 94.42 GiB。UvaBuffer：每个 rank 4 GiB（`prefill-p*.log` 的 `[uva_vmm]`）。

| 运行 / 时刻 | gtt=（card0, card16, …, card8） | 拆账 |
|---|---|---|
| 036 18:07:05（4 个池建完） | `745,186,186,186,186,186,186,186` | card0 = 4 × 186.26 = 745.0（4 个池的创建账全在这里）；其余各卡 = 自己实例那个池的 import 账（186）。GPU0 是 p0 池的「属主」，本卡映射不再重复计 |
| 036 18:10:19（稳态） | `965,379,…,379` | card0 = 745 + 188.8（Engram）+ 约 32（8 × UvaBuffer）= 965；其余各卡 = 186 + 188.8 + 4 = 379。18:08–18:10 其他卡 190→284→379 的两次阶跃，就是两张 94.4 GiB 表的 import |
| 037 19:41:16 → 18 | card0 1,328 → 失败 | p2 池在 `hipMemCreate of chunk 184/224 on node 0 error 2`（OOM）时失败，回退到匿名 mmap（`umbp-p2.log`）。此时创建账已接近 1,376 |
| 037 19:43 起 | `1349…1373,447,447,4,4,451,451,447` | card0 = 3 × 447.04 = 1,341 + UvaBuffer；p2（card32 / card40 = GPU4 / 5）只有 4：**hipHostRegister 的 447 GiB userptr 池不计入任何卡的 gtt_used** |
| 038 20:13:10 起 | `1341→1357,335,335,339,339,339,339,335` | card0 = 4 × 335.28 = 1,341.1 + 16（p2、p3 共 4 个 rank 的 UvaBuffer；p0、p1 的 UvaBuffer 因 node 0 预留检查回退了）；GPU4–7 = 335 + 4 |

物理内存（`host-monitor.txt` 的 `numa_free_gb=node0,node1`）：

* 036：1319,1249 → 320,732。node 0 少了 999 GB（930 GiB），与 card0 的 965 GiB 基本相等。UMBP 的「interleaved over 2 NUMA nodes」**没有生效**。
* 037 / 038：node 0 都被吃到 2–3 GB。
* 038：p0、p1 的 `[uva_vmm] ... NUMA node 0 fell below its 68.9 GiB reserve`，以及 p1 Engram 的同类报错（`prefill-p1.log`）。

## 2. 机制：为什么总是首卡

调用链（本地代码给了行号；其余标「上游」）：

1. `umbp_vmm_pool.c:270,307-308`：`prop = {Pinned, PosixFD, {HostNuma=3, node}}`，每 2 GiB 调一次 `hipMemCreate`。
   `:340-346` 对每个可见设备调 `hipMemSetAccess`。全程**没有**指定 GPU，也没有调 `hipSetDevice`。
2. CLR `hip_vm.cpp:133-170`：host 类 location 走 `hip::host_context`，并加上 `ROCCLR_MEM_HOST_NUMA` 标志（`:148`）。
   当前设备只作为 `svmDevices()[0]` 传进去（`:170`），后面并不参与物理分配。
3. CLR `rocmemory.cpp:920-930` 调到 `rocdevice.cpp:2559-2600` 的 `hostVmemAlloc`：从 **CPU agent 的内存池**调用
   `hsa_amd_vmem_handle_create(pool, size, PINNED, 0, …)`（`:2594`）。这个调用里没有任何 GPU agent，也没有任何 flag 能指定记到哪张卡。
4. 上游 ROCr 和 libhsakmt：CPU 池的分配走 `hsaKmtAllocMemory(node = CPU 节点)`，再到 `fmm_allocate_host`，再到
   `fmm_allocate_host_gpu(gpu_id = 0, …)`。gpu_id 为 0 时使用 **`g_first_gpu_mem`**，也就是 libhsakmt 枚举到的第一张 GPU。
   最后以 `KFD_IOC_ALLOC_MEM_FLAGS_GTT` 在**那张卡**上创建 GTT BO。
   libhsakmt 枚举的是 KFD 拓扑里**所有能打开 render 节点**的 GPU：`HIP_VISIBLE_DEVICES` 只在 HIP 层过滤，
   `ROCR_VISIBLE_DEVICES` 只在 ROCr 层过滤，二者都不影响 `g_first_gpu_mem`。这与 AUS 的 `xleg-test-numa3-rocr` 实测一致
   （`engram-cross-leg-share.zh-CN.md` §7.2、`engram_xleg.py:25-27`）。
5. 上游 amdgpu：GTT BO 的页来自该卡的 TTM pool（`ttm_pool_init(..., dev_to_node(dev))`），所以 **NUMA 节点由首卡决定，HostNuma 的
   node 号被忽略**。这与 AUS 的 12 次建表全部落在 node 0、本节点 036 中 node 0 少 930 GiB 的观测一致。
6. 映射：`hipMemSetAccess(device k)` 在 KFD 里把这个 BO 以 dmabuf 形式挂到卡 k（`kfd_mem_attach_dmabuf`），在卡 k 上产生一个
   sg 导入 BO。它计入**卡 k 的 GTT 管理器**（所以其他卡显示 186 / 379），但没有新的物理页，也不走 KFD 的额度预留。

所以只有在**本进程里让首卡变成别的卡**，才能改变创建记账。可行的办法是：让 libhsakmt 看不到其他卡，即在本进程里打开其他卡的 render
节点时返回 EPERM（libhsakmt 对 EPERM / ENOENT 的节点直接跳过，这也是容器设备 cgroup 的处理方式）。

## 3. 上限：每卡上限还是全局上限（目前分不开，但多半是全局的）

* 每卡 `gtt_total_GiB=1375`，等于 MemTotal 2,885,477,556 kB 的一半（1,375.9 GiB）。上游 amdgpu 在默认参数下把 GTT 大小设为
  `ttm_tt_pages_limit()`，TTM 的默认 `pages_limit` 就是内存的一半。
* 上游 KFD `amdgpu_amdkfd_reserve_mem_limit`：对 GTT 类型的分配，计入**全局**结构 `kfd_mem_limit.ttm_mem_used`，上限
  `max_ttm_mem_limit = ttm_tt_pages_limit() << PAGE_SHIFT`，同样是 1,375.9 GiB，超过就返回 -ENOMEM（hipMemCreate error 2）。
  dmabuf import 不做预留；userptr 只计入 `system_mem_used`（上限约为内存的 63/64）。
* 现在所有创建都在首卡上，所以首卡的 gtt_used 恰好等于全局 ttm_mem_used，037 的失败点无法区分是哪一个上限。
  无论是哪个，**VMM 路径下全节点的总量都不能超过约 1,376 GiB**。若是全局上限，把创建分散到各卡**也不能**多放。
  另外，node 0 的物理内存（约 1.3–1.4 TB 可用）也在同一个量级；在不分散的情况下，它是第三个同时顶住的上限。
* cr-X-038 的启动卡死：`engram_host_table.py:201-226` 的 `_check_reserve` 发现 node 0 低于 5% 预留，抛出 MemoryError。
  xleg 创建方（p1，pid 890）在 `engram_xleg.py:339` **已经** `_start_server()`，随后在 `:395-396` 回退。
  它从未把表 k 写进 `_tables`，所以其他实例的 rank0 连上来后，在 `:164` 的 `wait_for(k in _tables, timeout=_WAIT_S)` 里等满 1,800 s。
  up.log 里「waiting for vLLM HTTP … elapsed 1111s」就是在等这个。

## 4. 修复方案

### 4A. 要加大池：`UMBP_HUGEPAGES=1`（推荐用于 ≥ 300 GB/实例）

* kit 已经支持：`common.sh:109-114` 中的 `UMBP_DRAM_USE_HUGEPAGES`。MORI 用 MAP_HUGETLB 分配池，再 `hipHostRegister`，在 KFD 里是 userptr：
  只计入 `system_mem_used`，不计入 TTM / GTT。037 的 p2 已经证明：447 GiB 注册完成，`gtt=` 两卡只有 4。
  `umbp_vmm_pool.c:361-362` 只拦截 `flags == MAP_ANONYMOUS|MAP_PRIVATE` 的 mmap，带 MAP_HUGETLB 时 shim 自动不生效，也可以不加载。
* 当初放弃 userptr，是因为普通 4K 页会被 compaction / khugepaged 迁移，引发 KFD 驱逐（`umbp_vmm_pool.c:4-10`）。
  hugetlb 页不在可移动的 LRU 上，常规 compaction 不迁移，本节点 numa_balancing=0，因此没有这个问题。
* 前提和风险：
  * 宿主机必须预留大页。目前 `HugePages_Total: 0`。4 × 360 GB 约需 686,700 个 2 MB 页，最好按节点各一半：
    `/sys/devices/system/node/node{0,1}/hugepages/hugepages-2048kB/nr_hugepages`。这需要 root（经由 docker 特权容器也算），
    属于节点级改动，要先确认是否允许、作业结束后是否需要回收。
  * 大页预留之后，这部分内存不再给 page cache 和进程用。2.88 TB 的节点上，4 × 360 GB + Engram 0.2 TB + 进程和权重，
    需要算清余量；480 GB × 4 很紧。
  * MORI 日志里 `numa_node=-1`：大页从哪个节点取，取决于分配时的线程，最好按实例绑定 node（p0/p1 → 0，p2/p3 → 1）。
  * 注册耗时：037 中 4K 页注册 447 GiB 用了 37 s，大页不会更慢。
* 验证：`gtt=` 中池不再出现，每张卡只剩 Engram / UvaBuffer。`numa_free_gb` 两个节点按大页预留量下降。`umbp-p*.log` 出现
  `hugepages=true` 和 `host memory registered … 2/2 devices`。`host-telemetry` 的 `evicted_ms` 保持为 0。

### 4B. NUMA / 每卡均衡（不增加总容量）：`UMBP_VMM_OWN_GPUS` 补丁

做法：在 UMBP server 进程里，让 libhsakmt 只能打开本实例那两张卡的 `/dev/dri/renderD*`。这样首卡就变成本实例的第一张卡，
创建账和物理页都落在本实例的卡和它的 NUMA 节点上（GPU0–3 → node 0，GPU4–7 → node 1）。
HIP 的设备号随之变成 0..n-1，所以 constructor 里要把 `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` 改写成 `0,1`。
设备顺序不变，prefill rank 上报的 HIP 序号仍然一一对应。

加到 `w/instr/umbp_vmm_pool.c`（另需 `#include <fcntl.h>`）：

```c
/* UMBP_VMM_OWN_GPUS=visible (take HIP_VISIBLE_DEVICES) or a list of physical GPU indices (KFD topology order):
 * hide every other GPU's render node from this process (open() -> EPERM, which libhsakmt treats as "node not
 * accessible", like a device cgroup). libhsakmt's first GPU -- the one charged with every host VMM / GTT allocation
 * and whose TTM pool's NUMA node supplies the pages -- becomes this instance's first GPU. HIP then numbers the
 * remaining GPUs 0..n-1, so HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES are rewritten to 0..n-1. */
static int own_minor[16], n_own;

static int kfd_gpu_minors(int *minor, int max) /* render minor per GPU node, in KFD topology order */
{
    int n = 0;
    for (int node = 0; node < 256 && n < max; node++) {
        char path[96], line[128];
        snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
        FILE *f = fopen(path, "r");
        if (!f)
            break;
        long simd = 0, m = -1, v;
        while (fgets(line, sizeof line, f)) {
            if (sscanf(line, "simd_count %ld", &v) == 1) simd = v;
            else if (sscanf(line, "drm_render_minor %ld", &v) == 1) m = v;
        }
        fclose(f);
        if (simd > 0 && m > 0)
            minor[n++] = (int)m;
    }
    return n;
}

__attribute__((constructor)) static void own_gpus_init(void)
{
    const char *own = getenv("UMBP_VMM_OWN_GPUS");
    if (own && !strcmp(own, "visible"))
        own = getenv("HIP_VISIBLE_DEVICES");
    if (!own || !*own)
        return;
    int minor[64], n = kfd_gpu_minors(minor, 64), k = 0;
    char buf[256], list[256] = "", *save;
    snprintf(buf, sizeof buf, "%s", own);
    for (char *t = strtok_r(buf, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
        int i = atoi(t);
        if (i < 0 || i >= n || k >= 16) {
            note("UMBP_VMM_OWN_GPUS: GPU %s not in KFD topology (%d GPUs); nothing hidden", t, n);
            return;
        }
        own_minor[k] = minor[i];
        snprintf(list + strlen(list), sizeof list - strlen(list), "%s%d", k ? "," : "", k);
        k++;
    }
    n_own = k;
    setenv("HIP_VISIBLE_DEVICES", list, 1);
    setenv("CUDA_VISIBLE_DEVICES", list, 1);
    unsetenv("ROCR_VISIBLE_DEVICES");
    note("own GPUs %s: other render nodes hidden, HIP_VISIBLE_DEVICES=%s", buf, list);
}

static int hidden(const char *path)
{
    if (!n_own || !path || strncmp(path, "/dev/dri/renderD", 16))
        return 0;
    int m = atoi(path + 16);
    for (int i = 0; i < n_own; i++)
        if (own_minor[i] == m)
            return 0;
    return 1;
}

#define OPEN_HOOK(name, ...)                                                                          \
    {                                                                                                 \
        static int (*real)();                                                                         \
        if (!real)                                                                                    \
            real = (int (*)())dlsym(RTLD_NEXT, name);                                                 \
        if (hidden(path)) {                                                                           \
            errno = EPERM;                                                                            \
            return -1;                                                                                \
        }                                                                                             \
        return real(__VA_ARGS__);                                                                     \
    }
static mode_t open_mode(int flags, va_list ap) { return (flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE ? va_arg(ap, mode_t) : 0; }
int open(const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = open_mode(flags, ap); va_end(ap); OPEN_HOOK("open", path, flags, m) }
int open64(const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = open_mode(flags, ap); va_end(ap); OPEN_HOOK("open64", path, flags, m) }
int openat(int dirfd, const char *path, int flags, ...) { va_list ap; va_start(ap, flags); mode_t m = open_mode(flags, ap); va_end(ap); OPEN_HOOK("openat", dirfd, path, flags, m) }
int __open_2(const char *path, int flags) OPEN_HOOK("__open_2", path, flags)
int __open64_2(const char *path, int flags) OPEN_HOOK("__open64_2", path, flags)
```

为了自检，在 `build()` 成功之后，对每个设备 d 记录 `hipDeviceGetPCIBusId(d)`，与
`readlink /sys/class/drm/renderD<own_minor[d]>/device` 比对；不一致就打出明显的 note。

接线：`pipeline_xnf.sh:188-189` 的 vmm 分支改成
`export UMBP_ENV_EXTRA="UMBP_VMM_OWN_GPUS=visible"`。去掉 `UMBP_VMM_NUMA=interleave`：它本来就不生效，留着只会让日志误导人。
kit 对每个实例传入 `HIP_VISIBLE_DEVICES=$UMBP_GPUS`（`common.sh:113`），shim 读到之后改写，所以 kit 不用改。

风险：

* 若本版 libhsakmt 对 EPERM 的处理与上游不同，hsa_init 会失败，server 启动即退出（kit 的 `start_umbp` 会报 died）。
  所以要先单进程试一次（见下面的验证 1）。
* libhsakmt 若直接用 `syscall(SYS_openat)` 或静态链接的 open，hook 会失效，表现为一切照旧（首卡不变）。这同样会被验证 1 发现。
* server 只能看到本实例的两张卡。prefill 的 KV 本来就在这两张卡上，GEM IPC（`hip_gem_alloc.c` 的 dmabuf FD 导入）不受影响。
  但如果 MORI / UMBP 还有按全局 GPU 号做的事情（目前日志里没看到），会受影响。
* **不提升总量**：全局 KFD TTM 上限仍然是约 1,376 GiB（§3）。这个方案的收益是 node 0 不再被一侧吃光
  （038 中 Engram / UvaBuffer 的预留失败就是这么来的）、首卡不再单独顶到 1,375，以及 compaction 压力分摊到两个节点。

验证（都看 `host-telemetry.txt` 的 `gtt=` 和 `host-monitor.txt` 的 `numa_free_gb`）：

1. 单 server 冒烟：只起 p2（GPU 4,5），设 `UMBP_VMM_OWN_GPUS=visible`、池 200 GB。
   期望 `gtt=` 中 card32（GPU4）= 186、card40（GPU5）= 186、card0 = 0；node 1 少约 200 GB；
   `umbp-p2.log` 有 `own GPUs 4,5 … HIP_VISIBLE_DEVICES=0,1` 和 `2 devices`。
2. 4 个实例、200 GB：期望池建完后 8 张卡都是 186。稳态时 card0 = 186 + 188.8 + 32 ≈ 407，其余卡 ≈ 379（不再是 965 / 379）。
   node 0 和 node 1 各少约 400 GB，Engram 的 203 GB 仍在 node 0。

### 4C. 判定是全局上限还是每卡上限（一个诊断即可，建议先做）

在 4B 之上，只起两个 server（GPU 0,1 和 GPU 4,5），每个 760 GB（707.8 GiB，合计 1,415.6 GiB > 1,376，但每张卡都 < 1,375）。

* 第二个池中途出现 `hipMemCreate … error 2`，而每张卡的 gtt 都低于 1,375：说明是**全局 KFD TTM 上限**，结论是：要扩容只能走 4A。
* 两个都建成：说明只有每卡上限，4B 本身就能扩容。这时每张卡的余量不再是瓶颈，瓶颈变成各 NUMA 节点的物理内存
  （每个节点约 1.3 TB 可用，减去 Engram 和进程本身）。粗略估计每个节点能放两个约 500 GB 的池，具体要按实测的 `numa_free_gb` 来定。

### 4D. 不推荐 / 无效的做法

* `hipSetDevice(<实例卡>)`，或把 `prop.location` 改成某个 device id：host 位置的 `location.id` 是 NUMA 号；
  CLR 用的是 CPU agent 的池（`rocdevice.cpp:2559-2600`），当前设备不参与分配。
* `ROCR_VISIBLE_DEVICES`：AUS 实测无效（§7.2）。
* 把每次 `hipMemSetAccess` 只对一张卡做：只会少一个 import 账，创建账仍然在首卡。
* 用 render 节点直接创建 GEM GTT BO 再导入 HIP（仿照 `kit/deploy/docker/native/hip_gem_alloc.c`）：能按卡记账，也绕开 KFD 预留；
  但总量一旦超过 TTM 全局 `pages_limit`，TTM 会 swapout 其他未 pin 的 BO（包括 KFD 的 Engram / 池），引发驱逐。风险大于收益。

### 4E. engram_xleg 回退 bug（与本问题叠加后会导致启动卡死）

`engram_xleg.py:393-396`：当 `_state["role"] == "created"` 且建表失败时，应在回退之前登记一个失败条目
（例如 `_tables[k] = {"failed": repr(e), "ready": <已 set 的 Event>}`）。`_serve_one`（`:164-170`）遇到 failed 就回一个带 `"error"` 的
header，`_fetch` 收到后抛异常，attach 方立即回退到自建表，而不是等满 1,800 s。
更简单的做法：创建失败后关闭服务 socket 并释放 xleg.lock，attach 方的 `_connect` 失败，转去抢锁自建。

## 5. Engram（问题 3）

* 现状：xleg 只建一份（2 × 94.42 GiB），创建方是最先拿到锁的 P rank0（038 中是 p1 的 pid 890）。无论哪个实例创建，**都记在首卡
  和 node 0**，原因同 §2。8 个 rank 各自映射，所以每张非首卡 +188.8 import 账（不占内存）。UvaBuffer（`VLLM_UVA_VMM=1`）同理，
  8 × 4 GiB 都在首卡。
* 能不能挪：机制上可以，但创建方必须是一个**只看得到目标卡的进程**。vLLM 的 DP worker 不能这样屏蔽：屏蔽后设备号会变，
  DP / EP 之间的 P2P 也会断。可行的做法是做一个独立的「建表进程」：加载 4B 的 shim，设 `UMBP_VMM_OWN_GPUS=<比如 6>`，
  自己从 checkpoint 读两个 Engram 参数写入表，再沿用 xleg 现有的 FD 服务协议（`_serve_one` / `_fetch`、takeover）提供给所有 rank。
  这样 188.8 GiB 的创建账和物理页就会去到 GPU6 / node 1。工作量中等，需要在 vLLM 之外实现 Engram 分片的加载。
* 但要注意：如果 §4C 证明上限是全局的，挪到别的卡**不省任何额度**，只改善 NUMA 均衡。要把 Engram 移出 GTT 额度，
  就得改用 hugetlb 共享内存（`memfd_create(MFD_HUGETLB)` 或 hugetlbfs 文件），在各 rank 中 `hipHostRegister`（userptr，不计 TTM）。
  vLLM 现有的 /dev/shm 回退是 4K shmem 页，可移动，有驱逐风险，不建议长期使用。
* 简单的折中：池走 4A（hugepages）之后，GTT 里只剩 Engram 188.8 + UvaBuffer 32 ≈ 221 GiB，首卡和 node 0 都很宽裕，Engram 不必再挪。

## 6. 下一步（按顺序）

1. 4C 诊断（若在 4B 补丁之前做，只能得到「首卡 1,376」，分不出两种上限，所以要在 4B 之后做）。可以离线跑：
   只用 UMBP server，或用 `w/instr/test` 风格的小程序，不需要 vLLM。
2. 若上限是全局的：池改走 4A。这需要宿主机预留大页，有节点级权限问题，要先确认。
   预留之前，池上限按 (1,376 − 221) / 4 ≈ 289 GiB ≈ 310 GB 计算，建议 ≤ 280 GB，给预留检查和其他 GTT 留出余量。
3. 无论哪种情况，都合入 4B（NUMA 均衡）和 4E（避免 1,800 s 卡死）。
