# Stratum Performance & Memory Benchmarks

This document details Stratum's reproducible benchmark methodology, **fresh dual-GPU Stratum measurements** (post Rank 7 CPU hot-path optimization & hardware-specific regression budgets), **measured same-host head-to-head Vulkan comparisons against base Unreal Engine 5.9 (`5.9.0-preview-2`)**, and strictly separated **predefined synthetic reference target budgets** across four standardized 3D workloads plus both live demo games.

---

## 1. Reproducible Methodology & Test Host

### Hardware & Build Configuration

- **CPU**: AMD Ryzen 7 9800X3D (8C/16T Zen 5, AVX2 + FMA)
- **GPU0 (Discrete)**: NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`, Vulkan `1.4.357`, driver `620.85.02`, `32,623 MiB` VRAM, `timestampPeriod = 1.0 ns`, `VK_EXT_memory_budget` supported)
- **GPU1 (Integrated)**: AMD Ryzen 7 9800X3D Integrated 2-CU RDNA2 iGPU (`0x1002:0x13C0`, `RADV RAPHAEL_MENDOCINO`, Mesa `26.3.3`, Vulkan `1.4.363`, `timestampPeriod = 10.0 ns`, compute+indirect fallback for GFX10.3 mesh-shader errata)
- **System Memory**: 60 GiB RAM
- **OS**: Linux (`x86_64`, CachyOS)
- **Stratum Build**: C++23 Release (`-O3 -DNDEBUG -mavx2 -mfma -mf16c`, Ninja, standalone `stratum_bench`)
- **Base Unreal Engine 5.9 Reference**: Base UE `5.9.0-preview-2` (`/home/brandon/UE5.9-src`), `UnrealEditor -game -vulkan -RenderOffScreen` (`Development` config, warm shader cache, no Editor Slate UI; recorded on this identical workstation `2026-12-27`, commit `01c7157`)
- **Resolution**: `1280x720` headless offscreen Vulkan rendering (`r.ScreenPercentage 100`, VSync OFF, FPS uncapped)

### Measurement Rules (`benchmarks/src/benchmark_suite.cpp`)

- **Warmup + Timed Window**: `60` warmup frames followed by `300` timed frames per workload on both engines.
- **Zero Artificial Stalls**: No screenshot readbacks and no per-frame queue/device idle stalls occur inside the timed loop. Stratum reads GPU pass timings non-stalling via a 2-frames-in-flight `VK_QUERY_TYPE_TIMESTAMP` ring and computes exact P50/P95/P99 percentiles for total wall-clock, CPU, and GPU frame times.
- **System RAM**: Sampled identically from `/proc/self/status` (`VmRSS` steady-state average, `VmHWM` peak RSS).
- **VRAM**: Reported via `rhi::GpuAllocator` (`tracked_used_bytes` / `tracked_peak_bytes`) and `VK_EXT_memory_budget` (`driver_usage_bytes`), and cross-checked on the UE 5.9 same-host comparison with per-PID `nvidia-smi -q -d PIDS`.
- **Zero-Leak Teardown Gate**: Every workload verifies `MemoryTracker::total_live_bytes() == 0` after teardown.
- **Minimum Sample Counts**: No budget verdict can pass without measurements behind it. See [What a budget PASS requires](#what-a-budget-pass-requires).

### Reproduce Locally & Enforce Hardware Regression Budgets

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATUM_WERROR=ON
cmake --build build -j4

# Enforce hardware-specific regression budgets on GPU0 and GPU1 (non-zero exit on any violation)
./build/benchmarks/stratum_bench --scene all --frames 300 --gpu 0 --check-budget --budget-dir benchmarks/budgets --write-report build/budget_gpu0.json
./build/benchmarks/stratum_bench --scene all --frames 300 --gpu 1 --check-budget --budget-dir benchmarks/budgets --write-report build/budget_gpu1.json

# Or via unified CLI:
./build/src/cli/stratum bench --scene all --frames 300 --gpu 0 --check-budget --budget-dir benchmarks/budgets
```

### What a Budget PASS Requires

`--check-budget` (bench, CLI and all three demo games) and MCP `profiler.capture` share one evaluator, `core::evaluate_perf_budget()`. It fails closed when data is missing:

| Condition | Result |
|---|---|
| Fewer than `30` measured frames (`core::kMinPerfBudgetMeasuredFrames`) | **FAIL** on `measured_frames`; frame and CPU timings are left out of the report rather than listed as passing |
| A GPU time limit is configured and fewer than `30` frames have a resolved GPU timestamp | **FAIL** on `measured_gpu_frames`; GPU timings are left out |
| Enough frames, but a budgeted time or peak RAM is exactly `0` | **FAIL**, reported as "was not measured" |
| Peak VRAM or draw calls are `0` | Allowed; a software-rendered run uses no VRAM and an empty scene draws nothing |
| The workload is still running (MCP `profiler.capture`) | The teardown leak check is left out of the report |

Counts are frames that were drawn and timed, not frames that were requested: warm-up frames, simulation ticks skipped by `--render-interval` and MCP captures without a GPU do not count. The games only collect timings with `--headless`, so a windowed `--check-budget` run fails. The game limits in `software_cpu.json` are meant for a small image: pass `--width 320 --height 180` when checking the software renderer, because Aether Citadel at its default 1280x720 takes about 10 times longer per frame than the limit. GPU time is only reported by backends that measure it on the GPU (Vulkan timestamps, OpenGL timer queries); the D3D12, Metal, WebGPU and software backends report none, so D3D12, Metal and WebGPU cannot pass a profile with GPU limits, which includes `generic_gpu.json`. A profile can demand more samples for a scene with `"min_measured_frames"`, but a value below `30` is rejected when the profile loads.

The baseline comparison (`--baseline`, in `stratum_bench` and `stratum bench`) follows the same rule. It fails with fewer than `30` measured frames, when the run did not measure a time or RAM value that the baseline has, and when the baseline has no average frame time. Scenes without a baseline entry are listed as `[NOT CHECKED]`; the comparison fails if no scene has one. `--save-baseline` writes only after every requested check has passed, and refuses runs without enough measurements.

**Slow shared hosts.** `STRATUM_PERF_HOST_TIME_SCALE=<factor>` multiplies the frame and CPU time limits of profiles that set `"max_host_time_scale"`, up to that maximum. Only `software_cpu.json` does (`4.0`). GPU time, memory, VRAM, draw-call and leak limits are never scaled this way. A value that is not a plain number above `1` is ignored, which leaves the normal limits in place. The factor in use, combined with any Debug factor, appears as `time_scale` in text reports and `applied_time_scale` in JSON. CI sets `2`, because hosted runners share their CPUs with other jobs and frame times vary from run to run; leave it unset when checking a release.

Each check in the JSON report has a `kind` (`upper_limit`, `minimum_required` or `unmeasured`), and each scene lists `measured_frames`, `measured_gpu_frames` and `min_measured_frames`.

### Real-Time Stability Runs

The accelerated soaks run hours of simulation in minutes. They find leaks, but never sleep between frames, draw only a fraction of the ticks and cannot tell whether a player would have seen a stutter. `--real-time` runs at the speed of a real game instead:

```bash
# Built-in workload, 30 minutes, every tick drawn at 1280x720. --gpu-device picks the GPU
./build/src/cli/stratum soak --gameplay-soak --backend vulkan --gpu 1 --gpu-device 0 --real-time --minutes 30 --output-report build/soak.json

# The full Aether Frontiers world for one hour
./build-frontiers/run.sh --headless --backend vulkan --real-time --soak-hours 1 --json-report build/frontiers_soak.json

# Slower GPUs: 30 pictures per second. Two ticks and one picture share a deadline
./build-frontiers/run.sh --headless --backend vulkan --width 640 --height 360 --real-time --render-interval 2 --soak-hours 1
```

| Measured after the warm-up | Limit | Option (`stratum soak`) |
|---|---|---|
| Frames that end over 0.5 ms after their deadline | 1 % | `--max-late-frame-pct` |
| Pictures that take the GPU longer than one frame. It works in parallel, so a single slow picture makes no frame late | 1 % | `--max-late-frame-pct` |
| Longest frame, and longest picture on the GPU | 250 ms | `--max-longest-frame-ms` |
| Time given up because the game fell more than 250 ms behind | 0.5 % | |
| Growth of the process, and of the counted heap, that goes on through the whole second half of the run, as a rate. One single step does not count. Judged from about 21 minutes on; shorter runs say so | 16 MiB per hour | `--max-rss-growth-mib-per-hour` |
| C++ heap of the engine (Linux) | 32 MiB | `--max-rss-drift-mib` |
| Rest of the process memory, which belongs to the GPU driver | 192 MiB, and 32 MiB for growth that goes on through both halves of the run | `--max-driver-rss-drift-mib`, `--max-rss-drift-mib` |

Time spent on taking samples and, in Aether Frontiers, on checking save files is left out of frames and deadlines. The limits for validation errors, video memory, tracked memory and leaks at exit are those of the accelerated soak.

A run counts as passed only when it reached its end. `stratum soak` rewrites its report at every sample, so a crash, a lost GPU or a power cut still leaves the measurements up to that point, marked `"completed": false`. Aether Frontiers prints a line per sample for the same purpose. Ctrl+C ends either run in an orderly way, writes the report and exits with an error code.

Measured on 2027-01-01 with the full Aether Frontiers world, 30 minutes each:

| | AMD iGPU, `640x360`, 30 FPS | NVIDIA RTX PRO 4500, `1280x720`, 60 FPS |
|---|---|---|
| Result | **PASS** | **PASS** |
| Late frames | `0` of `52,200` | `1` of `104,400` (`0.001 %`) |
| Longest frame / longest picture on the GPU | `22.6 ms` / `29.5 ms` | `17.9 ms` / `17.3 ms` |
| Pictures that took the GPU longer than one frame | `0 %` | `0.015 %` (limit `1 %`) |
| Process growth in the second half | `0.0 MiB` per hour | `8.6 MiB` per hour (limit `16`), all of it outside the C++ heap |
| C++ heap, tracked memory and video memory | flat | flat |

The NVIDIA card was idle apart from the game. In an earlier run, with another program using the card most of the time, `1.58 %` of the pictures took too long and the run failed, so measure on a GPU that does nothing else. The AMD iGPU does not hold 60 FPS in this world even at `480x270`, where a frame takes about 19 ms.

**Engine or driver?** GPU drivers allocate inside the game's process, and NVIDIA's recompiles shaders in the background minutes into a run, which looks like a leak. On Linux, `stratum`, the sample games and the soak tests count every C++ allocation, and that driver does not use the C++ allocator, so the two can be judged separately. Mesa's hardware drivers do use it; their share counts as engine memory. Mesa's software renderer is judged by the whole process, as before. A game built against the SDK gets the same with `stratum_count_cpp_heap(<target>)` in its CMake file, as the three sample games do; without it, it is judged by the growth of the whole process. Outside Linux nothing is counted.

---

## 2. Fresh Dual-GPU Stratum Measurements & Hardware Budgets (`benchmarks/budgets/`)

### Dense Scene CPU Optimization (Rank 7)

Prior to Rank 7, `dense` (10,081 dynamic PBR instances) had regressed from `0.687 ms -> 1.075 ms` (`+56.5%`) on CPU while GPU time remained flat (`0.262 ms`). Profiling pinpointed five CPU hot spots inside `Renderer::render_world()` and `ecs::propagate_transforms()`:
1. Unconditional per-entity `cpu_material_params_` fill (`2.58 MB/frame`) + PCIe write-combined `memcpy` into `material_param_buf` even when zero custom `.stmat` v2 shaders were active (`-6.11 MiB` VRAM + huge CPU/bandwidth savings).
2. Per-frame heap churn in `std::unordered_map prev_entity_models_ / next_entity_models_` (`10,081` heap allocs + frees/frame), replaced by a zero-allocation flat generation-tagged `PrevEntityModelSlot` table skipped entirely in baseline PBR (`!nextgen_pbr`).
3. Per-entity `world.get<MaterialComponent>(e)` lookups replaced by archetype-level `World::each_chunk_opt<>()` + 64-slot direct-mapped mesh ID cache.
4. Flat-world zero-allocation fast path in `ecs::propagate_transforms()` when `!world.has_any<HierarchyComponent>()`.
5. Steady-state `AssetRegistry` revision caching in `sync_mesh_pool()` / `sync_texture_pool()`, `!adv_lighting` guard on `extract_world_lighting()`, and zero-entity early-outs in `ParticleRenderer`/`TerrainRenderer`/`FoliageRenderer`.

Result on GPU0 (`NVIDIA RTX PRO 4500 Blackwell`): **`dense` dropped from `1.075 ms` (`930.6 FPS`) to `0.410 ms` (`2,439.0 FPS`) — `-61.9%` (`2.62x` faster)**, surpassing even the original P0–P2 baseline (`0.687 ms`) by **`-40.3%`**, with identical draw counts (`6,003` main / `5,198` shadow) and zero visual regression (`test_visual_regression_gpu` 100% PASS with Khronos VVL + SyncVal).

### GPU0: NVIDIA RTX PRO 4500 Blackwell (`0x10DE:0x2C31`, `nvidia_rtx_pro_4500_blackwell.json`)

| Workload (`1280x720` Vulkan) | Avg Frame | P50 / P95 / P99 | FPS | CPU / GPU | Peak RSS | Tracked VRAM (Driver) | Budget Limit (Avg / P95 / RAM / VRAM) | Teardown | Gate |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`empty`** | **0.052 ms** | 0.051 / 0.058 / 0.158 ms | **19,180.0** | 0.052 / 0.042 ms | 283.2 MB | 36.1 MB (56.1 MB) | `0.35 / 0.65 ms`, `420 / 64 MiB` | 0 B | **PASS** |
| **`dense`** | **0.410 ms** | 0.405 / 0.435 / 0.494 ms | **2,439.0** | 0.410 / 0.260 ms | 295.8 MB | 40.1 MB (56.1 MB) | `0.75 / 0.95 ms`, `450 / 64 MiB` | 0 B | **PASS** |
| **`physics`** | **2.950 ms** | 2.892 / 3.971 / 4.118 ms | **339.0** | 2.950 / 0.137 ms | 300.9 MB | 36.9 MB (56.1 MB) | `4.50 / 6.50 ms`, `460 / 64 MiB` | 0 B | **PASS** |
| **`nextgen`** | **0.428 ms** | 0.411 / 0.531 / 0.625 ms | **2,335.2** | 0.428 / 0.405 ms | 305.8 MB | 129.6 MB (167.1 MB) | `1.50 / 3.50 ms`, `480 / 192 MiB` | 0 B | **PASS** |

### GPU1: AMD RADV RAPHAEL_MENDOCINO (`0x1002:0x13C0`, `amd_radv_raphael_mendocino.json`)

| Workload (`1280x720` Vulkan) | Avg Frame | P50 / P95 / P99 | FPS | CPU / GPU | Peak RSS | Tracked VRAM (Driver) | Budget Limit (Avg / P95 / RAM / VRAM) | Teardown | Gate |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`empty`** | **0.935 ms** | 0.934 / 0.973 / 1.001 ms | **1,069.6** | 0.935 / 0.931 ms | 112.1 MB | 36.5 MB (40.7 MB) | `2.00 / 2.50 ms`, `384 / 64 MiB` | 0 B | **PASS** |
| **`dense`** | **5.683 ms** | 5.686 / 5.767 / 5.855 ms | **175.9** | 5.683 / 5.680 ms | 119.0 MB | 40.5 MB (40.7 MB) | `8.50 / 10.00 ms`, `420 / 64 MiB` | 0 B | **PASS** |
| **`physics`** | **3.015 ms** | 2.869 / 4.026 / 4.237 ms | **331.7** | 3.014 / 2.587 ms | 121.2 MB | 37.3 MB (40.7 MB) | `5.50 / 7.50 ms`, `420 / 64 MiB` | 0 B | **PASS** |
| **`nextgen`** | **12.474 ms** | 12.468 / 12.558 / 12.761 ms | **80.2** | 12.474 / 12.457 ms | 121.5 MB | 130.7 MB (152.2 MB) | `16.67 / 19.00 ms`, `448 / 192 MiB` | 0 B | **PASS** |

### Live Demo Games (`--p3-all --verify-completion --check-budget`)

| Game | Hardware / Profile | Measured Frames | Avg / P95 Frame | Avg GPU | Peak RSS / VRAM | Teardown | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| **Aether Citadel** (full P3 campaign, 160 ticks) | GPU0 (`nvidia_rtx_pro_4500_blackwell`) | 156 | 10.41 / 19.27 ms | 1.14 ms | 381.7 / 197.0 MiB | 0 B | **PASS** (12/12) |
| **Aether Citadel** (full P3 campaign, 160 ticks) | GPU1 (`amd_radv_raphael_mendocino`) | 156 | 41.43 / 60.44 ms | 36.21 ms | 149.2 / 209.1 MiB | 0 B | **PASS** (12/12) |
| **Solaris Vanguard** (relocated pure-SDK, 180 ticks) | GPU0 (`nvidia_rtx_pro_4500_blackwell`) | 176 | 2.86 / 2.96 ms | 0.73 ms | 374.7 / 188.7 MiB | 0 B | **PASS** (12/12) |
| **Solaris Vanguard** (relocated pure-SDK, 180 ticks) | GPU1 (`amd_radv_raphael_mendocino`) | 176 | 34.25 / 34.96 ms | 33.18 ms | 146.8 / 200.2 MiB | 0 B | **PASS** (12/12) |
| **Aether Frontiers** (relocated pure-SDK, `--sim-ticks 300`, no `--p3-all`) | GPU0 (`nvidia_rtx_pro_4500_blackwell`) | 280 | 4.50 / 7.40 ms | 3.40 ms | 448.0 / 211.0 MiB | 0 B | **PASS** (12/12) |
| **Aether Frontiers** (relocated pure-SDK, `--sim-ticks 300`, no `--p3-all`) | GPU1 (`amd_radv_raphael_mendocino`) | 280 | 28.00 / 32.03 ms | 27.96 ms | 160.8 / 211.8 MiB | 0 B | **PASS** (12/12) |

---

## 3. Measured Same-Host Head-to-Head vs. Base Unreal Engine 5.9

All comparisons below use **fresh Stratum GPU0 measurements** paired strictly against **same-host measurements of base Unreal Engine `5.9.0-preview-2`** (`/home/brandon/UE5.9-src`, recorded `2026-12-27`, commit `01c7157` on the identical AMD Ryzen 7 9800X3D + NVIDIA RTX PRO 4500 Blackwell workstation, Linux Vulkan SM6, `1280x720`, 60 warmup + 300 timed frames). Cross-GPU comparisons are explicitly omitted when `stratum_bench` runs on non-matching hardware (`same_host_hardware_match == false`).

### Fairness & Methodology Notes

- **Baseline PBR Parity (`empty`, `dense`, `physics`)**: Lumen GI (`r.DynamicGlobalIlluminationMethod=0`), Lumen Reflections (`r.ReflectionMethod=0`), Virtual Shadow Maps (`r.Shadow.Virtual.Enable=0`, 2048 CSM), TSR (`r.AntiAliasingMethod=0`), Bloom (`r.BloomQuality=0`), and SSAO (`r.AmbientOcclusionLevels=0`) were disabled in UE 5.9 for lean deferred PBR parity.
- **UE 5.9 Out-of-the-Box Defaults (`empty_lumen`, `nextgen`)**: Run with UE 5.9's default Next-Gen stack enabled (`Lumen GI=1`, `Lumen Reflections=1`, `VSM=1`, `TSR=4`, `Bloom=5`, `SSAO=2`). Note that UE 5.9's Lumen software ray-traced GI/reflections and Virtual Shadow Maps are heavier, higher-order techniques than Stratum's `nextgen` workload (`32x8x32` probe GI + SSR + 2048 shadow map + TAA).
- **Two `dense` Variants in UE 5.9**: Measured both **`dense_actors`** (`10,081` individual `UStaticMeshComponent`s updated per frame — exact 1:1 per-entity parity) and **`dense_ism`** (`3` `UInstancedStaticMeshComponent`s using `BatchUpdateInstancesTransforms` — UE 5.9's best-case GPU-instanced C++ fast path).
- **Build Configuration Caveat**: Stratum ran as a standalone C++23 `Release` binary (`-O3 -DNDEBUG`). Because `/home/brandon/UE5.9-src` ships `UnrealEditor` precompiled in `Development` (and no prebuilt `UnrealGame` Shipping binary), UE 5.9 ran via `UnrealEditor -game -vulkan -RenderOffScreen` on a warm DDC shader cache (a cooked `UnrealGame` Shipping build typically trims ~10–20% CPU time and ~30–40% RAM, while GPU shader execution and GPU VRAM pools remain comparable).

### Frame Time, FPS & GPU Head-to-Head (`1280x720`, Vulkan, GPU0 RTX PRO 4500 Blackwell)

| Workload Comparison | Stratum Avg (P50 / P95 / P99) | Stratum FPS | Stratum GPU | UE 5.9 Avg (P50 / P95 / P99) | UE 5.9 FPS | UE 5.9 GT / RT / GPU | Measured Speedup | GPU Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`empty`** vs. UE 5.9 Matched Baseline PBR | **0.052 ms** (0.051 / 0.058 / 0.158) | **19,180.0** | **0.042 ms** | 0.870 ms (0.854 / 1.018 / 1.171) | 1,149.1 | 0.459 / 0.866 / 0.344 ms | **16.69x** | **8.19x** |
| **`empty`** vs. UE 5.9 Default (Lumen+VSM+TSR) | **0.052 ms** (0.051 / 0.058 / 0.158) | **19,180.0** | **0.042 ms** | 1.206 ms (1.174 / 1.480 / 1.954) | 829.1 | 0.477 / 1.205 / 1.329 ms | **23.13x** | **31.64x** |
| **`dense`** vs. UE 5.9 Individual Components (`10,081` 1:1) | **0.410 ms** (0.405 / 0.435 / 0.494) | **2,439.0** | **0.260 ms** | 13.497 ms (13.404 / 15.770 / 16.707) | 74.1 | 12.129 / 13.430 / 1.501 ms | **32.92x** | **5.77x** |
| **`dense`** vs. UE 5.9 Batched ISM (Best-Case 3 ISMs) | **0.410 ms** (0.405 / 0.435 / 0.494) | **2,439.0** | **0.260 ms** | 1.273 ms (1.263 / 1.434 / 1.572) | 785.7 | 1.266 / 1.098 / 1.134 ms | **3.10x** | **4.36x** |
| **`physics`** vs. UE 5.9 Chaos Physics (`2,048` bodies, 60 Hz) | **2.950 ms** (2.892 / 3.971 / 4.118) | **339.0** | **0.137 ms** | 9.333 ms (9.338 / 11.025 / 11.920) | 107.1 | 9.334 / 3.424 / 0.803 ms | **3.16x** | **5.86x** |
| **`nextgen`** vs. UE 5.9 Full Stack (Lumen+VSM+TSR+Skin+Audio) | **0.428 ms** (0.411 / 0.531 / 0.625) | **2,335.2** | **0.405 ms** | 1.701 ms (1.619 / 2.220 / 3.114) | 588.0 | 0.582 / 1.284 / 1.539 ms | **3.97x** | **3.80x** |

### System RAM & Driver VRAM Head-to-Head (`1280x720`, Vulkan, GPU0)

| Workload Comparison | Stratum Steady RSS | UE 5.9 RSS | RAM Ratio (Reduction) | Stratum Driver VRAM (Tracked) | UE 5.9 VRAM (`nvidia-smi`) | VRAM Ratio (Reduction) |
|---|---:|---:|---:|---:|---:|---:|
| **`empty`** vs. UE 5.9 Matched Baseline PBR | **283.2 MB** | 3,319.3 MB | **0.085x** (**11.7x** less) | **56.1 MiB** (36.1 MB) | 678.0 MiB | **0.083x** (**12.1x** less) |
| **`empty`** vs. UE 5.9 Default (Lumen+VSM+TSR) | **283.2 MB** | 3,532.4 MB | **0.080x** (**12.5x** less) | **56.1 MiB** (36.1 MB) | 1,278.3 MiB | **0.044x** (**22.8x** less) |
| **`dense`** vs. UE 5.9 Individual Components (`10,081` 1:1) | **295.8 MB** | 3,608.5 MB | **0.082x** (**12.2x** less) | **56.1 MiB** (40.1 MB) | 750.0 MiB | **0.075x** (**13.4x** less) |
| **`dense`** vs. UE 5.9 Batched ISM (Best-Case 3 ISMs) | **295.8 MB** | 3,312.8 MB | **0.089x** (**11.2x** less) | **56.1 MiB** (40.1 MB) | 742.0 MiB | **0.076x** (**13.2x** less) |
| **`physics`** vs. UE 5.9 Chaos Physics (`2,048` bodies, 60 Hz) | **300.9 MB** | 3,460.5 MB | **0.087x** (**11.5x** less) | **56.1 MiB** (36.9 MB) | 742.7 MiB | **0.076x** (**13.2x** less) |
| **`nextgen`** vs. UE 5.9 Full Stack (Lumen+VSM+TSR+Skin+Audio) | **296.2 MB** | 3,387.7 MB | **0.087x** (**11.4x** less) | **167.1 MiB** (129.6 MB) | 1,273.0 MiB | **0.131x** (**7.6x** less) |

---

## 4. Predefined Synthetic Reference Target Budgets (Non-Measured)

In addition to the measured same-host UE 5.9 numbers (Section 3) and hardware-specific regression profiles (`benchmarks/budgets/*.json`, Section 2), `stratum_bench` emits a separate **`predefined_target_budget`** JSON block (`"is_measured": false`) containing static literature-derived design thresholds (`empty: 4.20/3.00 ms`, `dense: 18.50/12.00 ms`, `physics: 24.00/16.00 ms`, `nextgen: 28.00/18.00 ms`). These are **non-measured synthetic design ceilings** and are strictly separated from `measured_same_host_ue59` (`"is_measured": true`) so literature targets can never be confused with same-host measurements.
