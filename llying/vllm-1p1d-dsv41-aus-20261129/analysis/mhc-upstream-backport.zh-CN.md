# mHC 上游回移（mhc-speedup #3）：upstream aiter Mega-MHC 作为运行时 JIT 模块（2026-12-06，crusoe，未上 GPU）

## 0. 结论

- 回移内容：ROCm/aiter main `ca48ac131a`（#8840 的合入提交）的 `csrc/kernels/mega_mhc.cu`，包含镜像（aiter 0.1.29，= main `43840aee7c` + gfx1250 守卫）之后全部 5 个 Mega-MHC 提交：
  - #7818（11-19）：large-M post tile 改为 ping-pong LDS，两组 wave 交错；未暂存的 collapse 列留在寄存器；任意不规则 T>4096 走 split tail。16k post 361.6 → 335.5 µs（−7.2%）。
  - #8402（11-23）：builtin 向量元素类型，只影响编译（本地改回镜像写法，见 §2）。
  - #8694（11-26）：**修复 gfx950 packed FP32 `op_sel` 隐患**。`v_pk_fma_f32 … op_sel:[0,1,0]` 在同一 SIMD 上有别的 wave 跑 MFMA 时，lanes 48..63 读到 0，collapse 丢掉一个 stream 项（16 行组的 12..15 行，layer input 静默出错）。现在所有 collapse 都改用标量 FMA。另外新增 post192（T 129..256）、mid768（T 513..768），split-K 收尾更短。
  - #8663（11-26）：mid256 finisher 由 wave 4 发布。
  - #8840（12-01）：9..128 行的 post+pre 调用走 small_m（每行一个 WG），与原 small 逐位相同。
- **隐患与我们直接相关**：P / D 的 aux 流 GEMM（MFMA）与 mHC 并发；P large（V11）和 D mid1024 / mid2048（distributed_tiles）的 collapse 都在受影响范围内。gsm8k 目前正常，但这是静默错误，出现频率取决于同 SIMD 上的并发情况。
- 预期收益（kernel 层，按上游 PR 数据推算，需单测 T 节确认）：
  - P：32k 满步 38 个 post seam（V11 large）约 −7%。即 bf16 791 → 约 735 µs、mxfp8 829 → 约 770 µs，**合计约 −2 ms/步**（470 ms 步长的 −0.4%）。
  - P：no-post large ≈ 0；replay 层的小 T 调用（post192 / small_m −15…20%）约 −0.1 ms。
  - D：963 行（mid1024）1.02×，1152 行（mid2048）1.01×，**约 −0.05 ms/步**。上游**没有**修 1025–2048 行断崖（main 仍是 mid2048 split 2），这仍是 mhc-speedup 的 #2。
  - 端到端：P 是瓶颈，约 +0.1…+0.4%。主要价值是去掉隐患。

## 1. 交付物

| 文件 | 作用 |
|---|---|
| `w/instr/vendor/mega-mhc-upstream/` | `csrc/kernels/mega_mhc.cu`（上游原文 + `vpd-local.patch`）、`csrc/pybind/mega_mhc_pybind.cu`（与镜像相同）、`upstream-ca48ac13/`（原文 .cu / .py / op_tests，仅作参考）、`SOURCE.txt`（来源、sha256、提交列表）。`prebuilt/` 由单测写入。 |
| `w/instr/mhc_upstream.py` + `.pth` | `VPD_MHC_UPSTREAM=1` 时替换 `aiter.ops.mega_mhc.mega_mhc`。用镜像自己的 `aiter.jit.core.build_module` 按 `module_mega_mhc_stream_h5120` 的配方编译成**新模块名** `module_vpd_mega_mhc_up_h5120`，优先加载 `prebuilt/`（stamp 校验：源码、flags、镜像头文件、aiter / torch / HIP 版本、arch）。 |
| `w/scripts/mhc_upstream_test.py` + `.sh` | 单测 + 微基准：`GPU=<i> bash scripts/mhc_upstream_test.sh <name>`，约 15–40 分钟（主要是 JIT 编译）。 |
| `w/arms/k49-k45-mhcup.sh` | k45 + `mhc_upstream`。P_ENV_X / D_ENV_X 都设 `VPD_MHC_UPSTREAM=1`、`VPD_MHC_UPSTREAM_JIT=0`，vendor 目录只读挂到 `/opt/vpd/mega-mhc-upstream`。没有 `prebuilt/PASS.json` 时拒绝运行。GATE=1。需要 DMOE_A4_TAG。 |

## 2. 实现要点

- **路由**。vLLM 所有 Mega-MHC 调用都在调用时执行 `from aiter.ops.mega_mhc import mega_mhc`（`rocm_aiter_ops._mega_mhc_seam`、`mega_mhc_prepare_stream`），所以替换模块属性就能覆盖下面所有调用，P / D 两条腿都包括：
  - post bf16 / mxfp8；
  - Engram 和第 0 层的 no-post（含 `mhc_l0_mega`）；
  - aux overlap 门控；
  - scratch 预热。
- **何时走上游 kernel**。条件：gfx950、≥256 CU、无 CU mask、H=5120、Sinkhorn 20、`w_preshuffle_bf16`、无显式 workspace、非 `res_preshuffle`、不在 torch.compile 追踪中。其余调用一律走原函数。
- **变体选择**与上游 gfx950 一致：post192、mid768、small_m（每次调用单独判断）、任意不规则 T 的 tail，其余与镜像相同。调用的 ID 表也来自上游（24 / 25 / 26 是新增的）。
- **scratch**：用私有的 aiter `_Scratch`，按 (device, stream) 分开，增长规则和捕获规则与 stock 相同。容量取 max(上游需求, stock 需求)。非捕获时同步扩大 stock scratch，这样回退到 stock 时不会遇到"捕获中不能分配"。
- **回退**：
  - 编译或加载失败：整个进程用 stock，打一行日志。
  - 某次调用抛异常（参数检查、AITER_CHECK、启动错误）：这次调用和本进程后续调用都用 stock，打一行日志。
  - 每个 rank 自己决定，不涉及集合通信，不会造成 DP 不同步。
  - kernel 内的 GPU fault 无法捕获，由单测先覆盖所有形状类别。
- **日志**：每进程一行 `patched`，一行模块来源（`[prebuilt]` / `built in Ns`），每种变体首次调用各一行，失败一行，退出时一行计数。
- **两处本地改动**（`vpd-local.patch`，不改 kernel）：
  1. #8402 的 `__bf16` 向量 bit_cast 改回镜像 clang 编过的 `unsigned short` 写法。`VPD_MHC_PK_BF16X2=1` 切回上游写法，默认构建失败时会自动重试一次。
  2. gfx1250 host 分派与镜像一样用 `AITER_MHC_GFX1250` 守住。我们传 0，也不编 `mega_mhc_gfx1250.cu`。
- **依赖检查**：上游 .cu 与镜像 .cu 做 token diff，没有新的 `opus::`、`aiter::`、`__builtin` 标识符。`mega_mhc.h` 和 pybind 文件与镜像完全相同。

## 3. 单测（`mhc_upstream_test.sh`）

- **0 节**：在容器里 JIT 编译，检查 pybind11 ABI 与 `module_aiter_core` 一致，`.so` 含 gfx950 代码。
- **R 节**：
  - vLLM 的 `mhc_mega_post_pre_delayed_rms_norm[_mxfp8]` 和 `mega_mhc_prepare_stream` 实际走到上游 kernel，输出与直接调用相同；
  - 显式 workspace 走 stock，计数正确；
  - 列出各 T 下上游与 stock 的变体对照。
- **C 节**：T ∈ {963, 1152, 2048, 16384, 32768}，另加新区间 {9, 100, 128, 200, 256, 640, 4097, 8320}。模式 post / no_post / no_post_identity，输出 bf16 / mxfp8，用真实的第 2 层 `hc_ffn` 权重。
  - 上游与 stock 分别对 fp64 参考：
    - 门控误差 ≤5e-5；
    - layer input ≤ max(1.01 ulp, stock 的误差)；
    - R′ ≤1 ulp。
  - 上游对 stock：layer input ≤1 ulp，门控 ≤1e-5，R′ 失配 ≤1e-6。
  - MXFP8：scale 逐位相同，code 是自身 norm 的 RNE。
  - 混合 T 调用序列的 CUDA graph 重放 5 次 == eager。
- **H 节（#8694 隐患）**：每个 kernel 跑 40 次，与自身安静时的输出对比，旁边另一条流上同时跑 MFMA：
  - `HOG=mfma`：hipcc 现编一个无 LDS 的持久 MFMA kernel，每 CU 2 个 WG，保证与 Mega-MHC 的 WG 能共驻；
  - `HOG=gemm`：hipBLASLt bf16 GEMM，也就是引擎 aux 流实际在跑的东西。
  - 统计每种组合下逐位不同的次数和 layer input 粗错（>4 ulp）的次数。
  - **门控只要求上游 0 次粗错。** stock 出错的次数作为隐患复现的证据打印。
- **T 节**：用 CUDA graph 加轮换 buffer，分别计时 stock 与上游的 post bf16、post mxfp8、no-post mxfp8。输出：
  - `RESULT step P T=32768`：20 + 18 + 2 个 seam 共省多少 ms/步；
  - `RESULT step D T=963 / 1152`：40 + 37 + 2 个 seam 共省多少 ms/步。
- PASS 后把 `.so`、stamp 和 PASS.json 写入 `prebuilt/`。引擎直接加载它，不在每个容器里再编译 10 分钟以上。

## 4. 风险

1. **编译**：上游源码只做过 token 级核对，没有在镜像里实际编译过。如果镜像 clang 不接受上游的某些写法，build 会失败，单测会 FAIL；引擎会回退到 stock，不会坏。
2. **数值**：上游 PR 声称除隐患外输出不变。如果 C 节出现 up-vs-stock 的 ulp 差，需要先看是哪个变体。无论如何首轮 GATE=1。
3. **H 节的覆盖范围**：
   - large post（LDS 154 KB）几乎不能和用 LDS 的 GEMM 同 CU 共驻，所以 stock 在 `HOG=gemm` 下可能复现不出来。`HOG=mfma`（无 LDS）才是最坏情况。
   - 上游 0 次粗错是证据，不是证明（PR 作者也是这么表述的）。
4. **性能**：#8694 在 16k 比 #7818 慢 1–2%（标量 collapse）。32k 的实际收益以 T 节为准；如果 P 节省 < 1 ms，k49 只作为正确性修复，与别的候选一起跑。
5. **运维**：
   - prebuilt 与镜像绑定（stamp 不匹配就回退 stock，并打 "unavailable" 日志）。换镜像后要重跑单测。
   - `VPD_MHC_UPSTREAM_JIT=1`（`MHCUP_JIT=1`）允许在引擎内编译，但会拖慢启动。
6. **未覆盖的调用**：显式 workspace 的调用（目前 vLLM 没有；如果以后做 mhc-speedup 的 #2 d_mhc_mid2k）仍走 stock kernel。
7. **其他**：登录节点的 `/tmp/re.py`（属主 xiaobizh）会劫持在 `/tmp` 下启动的 Python。本次用 `python3 -I` 规避，没有删除它。
