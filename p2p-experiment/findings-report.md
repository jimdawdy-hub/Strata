# Strata experimental CUDA peer/NVLink handoff patch

A local opt-in patch is prepared and built. Enable with `STRATA_SPLIT_P2P=1` in the environment of the newly built engine. It places each eligible stage-boundary payload in receiver GPU VRAM; the writer accesses it through CUDA P2P, which can use NVLink when the hardware/topology supports it. Every boundary is independently validated with the actual store kernel; unsupported pairs, allocation failures and incorrect-data probes retain the existing host-RAM path. A CUDA execution/context error aborts startup rather than being concealed. Both pipeline-window buffer sets are covered; ready flags remain in host RAM. Buffers outlive their verifiers, and the switch is off by default.

This changes activation handoffs only. It does not pool expert caches, merge two cards into one logical GPU or introduce tensor parallelism. The performance gain is unmeasured and may be small because the payload is small relative to expert-weight traffic.

Validation completed:

- NVIDIA CUDA13.4 full engine build forSM75 andSM120 passed; CLI version/help passed.
- Physical GPU2(RTX5000)→GPU3(RTX4000), and reverse: exact peer copies and kernel stores passed on the current PCIe topology.
- The patch's buffer helper passed16 changing-payload captured writer/reader graph rounds of65536words in each direction, including a pre-primed reader cache.
- Same-device/unaligned-size/oversized-allocation cases, device restoration and unsupported GeForce/Quadro host-fallback cases passed.
- Feature-compiled-out C++ syntax check, whitespace check and reverse patch-application check passed.

Not validated: actual NVLink hardware, whole-model output equivalence or speed, overlapped/pipelined full-model runs, HIP/SYCL native builds(toolchains unavailable). The feature is compiled only in the NVIDIA CUDA target; HIP/SYCL do not receive the new peer implementation. This is an experimental local patch, not an upstream-ready multi-backend release.

The production engine binary remains unchanged(SHA25621cb8dd0c744c84176a019ef3cfebd27997968f211b197429df897cc6af92788), and PID869192 still serves four-GPU Qwen at153600context. No model reload, restart or production activation occurred. DeepSeek remains unloaded and its original worker/container remain paused.

Built engine: `/home/jim/strata/build-sm75-sm120/strata`.
Test executable: `/home/jim/strata/build-sm75-sm120/strata-peer-handoff-check WRITER READER`(CUDA ordinals in that process).
Reviewable diff: `strata-cuda-peer-handoff.patch`; exact source hashes and test outputs: `handoff-tests.json`.

CUDA transport reference: https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html .


## Brief PCIe handoff latency check

Completed 2026-11-16T21:01:01.874664-06:00; the entire compile/run check took25.4seconds. No NVLink installed, no model reload, no full-model A/B. All transfer correctness checks passed.

| Physical direction | Host-RAM path, us | Peer-VRAM path, us | Latency reduction |
|---|---:|---:|---:|
| GPU2 → GPU3 | 57.06 | 42.87 | 24.9% |
| GPU3 → GPU2 | 57.40 | 46.65 | 18.7% |

256KiB synthetic payload using captured writer/reader copy graphs and the same synchronization for both routes. Host/peer/host order in each direction; six measured200-handoff batches after warmup. The first direction is the QuadroRTX5000→RTX4000 boundary used in the current four-GPU stage order. Absolute saving is14.18microseconds there. This is a component-latency improvement, not a model tokens/second improvement; the effect on full decode remains unmeasured and may be very small.

All test processes have exited. Qwen stays loaded on the original production binary. The longer full-model test is deferred until tomorrow when the user is ready; no automatic test scheduled.


## Patched engine enabled: one300-token smoke inference

Completed 2026-11-16T21:44:05.800204-06:00. Generated300tokens at42.8tok/s; first token0.901s; inference total7.849s. Reload took555.5s. STRATA_SPLIT_P2P=1is active and the QuadroRTX5000→RTX4000boundary validated its409728-byte peer-VRAM handoff; other boundaries retain host RAM. The model remains loaded, with zero model swap. The controller has exited; no additional tests scheduled. This single cold short-prompt run establishes smoke functionality, not a causal TPS gain or150Kpopulated-context result. Full exact active config and runtime identity: [activation report](/home/jim/Benchmarks/strata-nvlink-feasibility-20261116/activation-300/report.md). This supersedes the earlier not-activated/production-unchanged status from initial component testing.

```json
{
  "exe": "/home/jim/strata/build-sm75-sm120/strata",
  "args": [
    "--pack",
    "/home/jim/Benchmarks/qwen38-flash-next-20261116/pack",
    "--native",
    "/home/jim/Strata-data/models/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
    "--expert-profile",
    "/home/jim/Benchmarks/qwen38-flash-next-20261116/expert-profile.bin",
    "--expert-cache",
    "auto",
    "--prefill",
    "4096",
    "--spec",
    "4",
    "--spec-min-p",
    "0.5",
    "--mtp",
    "/home/jim/Strata-data/mtp/rt",
    "--max-context",
    "153600",
    "--kv",
    "int8",
    "--ple-io",
    "ram",
    "--kv-resident",
    "32768",
    "--trim-stage-weights",
    "--vision",
    "--vram-reserve-later-mib",
    "1536",
    "--pool-workers",
    "48",
    "--vram-reserve-mib",
    "900"
  ],
  "cwd": "/home/jim/strata",
  "tokenizer": "/home/jim/Benchmarks/qwen38-flash-next-20261116/pack/tokenizer",
  "model_name": "qwen3.8-flash-next-unsloth-ud-q4_k_xl",
  "log": "/home/jim/Benchmarks/strata-nvlink-feasibility-20261116/activation-300/engine.log",
  "lib_dirs": [
    "/home/jim/strata/build-sm75-sm120",
    "/home/jim/strata/.venv/lib/python3.14/site-packages/nvidia/cu13/lib"
  ],
  "port": 8080,
  "env": {
    "STRATA_HC_Q8": "1",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "OMP_NUM_THREADS": "48",
    "STRATA_SPLIT_P2P": "1"
  },
  "gpu": [
    0,
    2,
    3,
    1
  ],
  "gpus_asked": true,
  "layer_split": "auto",
  "reasoning_budget_tokens": 1024,
  "reasoning_loop_recovery": "recover",
  "reasoning_close_retry": true,
  "vision": {
    "exe": "/home/jim/strata/engine/strata-vision",
    "mmproj": "/home/jim/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf",
    "model": "/home/jim/Strata-data/models/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
    "gpu": false,
    "max_tokens": 300,
    "threads": 4
  },
  "args_written": [
    "--pack",
    "/home/jim/Benchmarks/qwen38-flash-next-20261116/pack",
    "--native",
    "/home/jim/Strata-data/models/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
    "--expert-profile",
    "/home/jim/Benchmarks/qwen38-flash-next-20261116/expert-profile.bin",
    "--expert-cache",
    "auto",
    "--prefill",
    "4096",
    "--spec",
    "4",
    "--spec-min-p",
    "0.5",
    "--mtp",
    "/home/jim/Strata-data/mtp/rt",
    "--max-context",
    "153600",
    "--kv",
    "int8",
    "--ple-io",
    "ram",
    "--kv-resident",
    "32768",
    "--trim-stage-weights",
    "--vision",
    "--vram-reserve-later-mib",
    "1536",
    "--pool-workers",
    "48",
    "--vram-reserve-mib",
    "900"
  ],
  "host": "127.0.0.1",
  "gpu_order": "as_given"
}
```


## Patched Qwen warmed256-token check

# Patched Qwen: warmed256-token photosynthesis request

Completed 2026-11-16T21:50:53.549434-06:00. Same exact request JSON as the earlier four-GPU unpatched standard2repeat:29inputtokens,22cached,256output,greedy/seed42,thinkingoff. No model restart. Two requests only: one warmup then one measured repeat; combined active inference time9.35s. Patched Qwen remains loaded.

| Run | Decode tok/s | First token,s | Whole request,s |
|---|---:|---:|---:|
| Earlier unpatched first pass | 44.9 | 1.115 | 6.787 |
| Earlier unpatched warmed repeat | 43.1 | 0.542 | 6.460 |
| Patched warmup now | 57.8 | 0.420 | 4.824 |
| Patched warmed repeat now | 61.7 | 0.389 | 4.518 |

The measured warmed repeat is43.2%higher decode TPS than the earlier warmed unpatched request, with30.1%less whole-request time. This is an observed deployment comparison, not a controlled causal patch gain. The patched engine is a local source build and the earlier control a different prebuilt binary; cache/clock/scheduling conditions and one repetition per state also limit inference. The14-microsecond component handoff saving alone does not establish the cause of this much larger difference. A same-build P2Poff/on model comparison remains deferred; no additional tests scheduled tonight.

Raw request/response/SSE data,answers,metadata and timings are retained in this folder. Model window153600; the test input is short, not a populated150Kcontext.



## Same-build patch-off warmed256-token check

# Same-build patch-off warmed 256-token comparison

Completed 2026-11-16T22:10:55.546714-06:00. The same local Strata0.1.56 CUDA13.4 executable (SHA256`ad2cb4ea2ff8e6571d0922c35d33b469a62adeece502087c3722577f54bc8d5c`) was reloaded with `STRATA_SPLIT_P2P=0`. GPU order0,2,3,1,48workers,153600-token configured context, model, engine arguments and library paths match the patch-on run. Only the P2P flag and output log destination changed in the engine configuration. The service now points to `/home/jim/Benchmarks/qwen38-4gpu-150k-20261116/patch-off-warm256/config.json`. No source rebuild. Startup took 565.61s.

Same exact photosynthesis request JSON:29input tokens,256output tokens,temperature0,seed42,thinkingoff. One cold warmup followed by one measured repeat. Both compared warmed rows reused22prompt tokens. This tests a short prompt within a153600-token window, not a populated150Kcontext.

| State | Decode tok/s | First token,s | Whole request,s | Cached input tokens |
|---|---:|---:|---:|---:|
| Original prebuilt, historical warmed |43.1|0.542|6.460|22|
| Local build, P2P on, previous warmed |61.7|0.389|4.518|22|
| Same local build, P2P off, cold warmup |41.7|0.908|6.987|0|
| Same local build, P2P off, warmed |59.3|0.398|4.691|22|

The on measurement is4.05%higher decode TPS and3.70%shorter whole-request time than off. The earlier43.2%deployment difference cannot be assigned wholly to the handoff patch: most of that observed speed increase is also present with P2P off. This does not identify whether build differences or runtime/cache conditions explain the historical gap. One warmed sample per state, different reload histories, GPU clocks, speculative choices and expert-cache state prevent a firm causal4%claim. Patch-on had more prior requests before its recorded warmup. No sustained multi-prompt, repeated alternating-state or populated150Ktest was run here.

Both off requests finished in11.69s of inference. The CUDA process environment confirms `STRATA_SPLIT_P2P=0`; no validated receiver-VRAM P2P boundary appears in this startup log. Qwen stays loaded with the patch OFF, no automatic restoration or additional test scheduled. Swap use remains0. The original LegalReasonBench process/container remain paused. Raw request/response/SSE,answers,configuration,previous service backup and executable hash are retained in this directory.



## Source-build speed investigation: adaptive expert-cache history

# Why the apparent source-build speedup is largely a benchmark warmup effect

Investigated 2026-11-16T22:24:00.331912-06:00. Same loaded Qwen3.8Flash-Next UD-Q4_K_XL, four GPUs0,2,3,1,153600-token window,48workers,local executable SHA256`ad2cb4ea2ff8e6571d0922c35d33b469a62adeece502087c3722577f54bc8d5c`,P2P OFF. No reload,rebuild,or system setting change during this investigation. Five requests used28.15s of active inference. Qwen remains loaded with P2P off.

## Main finding

The earlier43.1tok/s and new59.3tok/s observations did not have equivalent expert-cache history. The old suite interleaved Python,photosynthesis,HTML and thinking prompts. The new warmup immediately repeated photosynthesis. Matching22cached prompt tokens controls prefix reuse; it does not control which model experts the GPU currently holds.

Strata's adaptive tier is enabled by default:every4verification rounds it can replace up to96less-used GPU experts with frequently routed missing experts,decaying usage counts by0.7. These defaults are in`src/program/generate.cpp` (adapt_every near878,adapt_swaps near914),usage allocation near12248,the adaptive selection near12520and its decode call near18542. The initial startup description PROFILE/no eviction describes the initial allocation policy; the subsequent adaptive tier still exchanges experts. This explains why consecutive same-prompt tests can become much faster without changing the executable. Revisit performance using matched request history rather than a claim that source compilation alone produced a38%gain.

Historical warmed prebuilt:43.1tok/s,expert-cache hits85.4%,23115uncached pool lookups. Local patch-off immediately repeated prompt:59.3tok/s,95.0%,7670uncached pool lookups. Both accepted164draft tokens,with22inputtokensreused; offered drafts241versus230. No input/output file reads were measured during either warmed request. Counter definitions exclude additional mapped-PCIe/peer expert reads,which the log reports separately; do not call these percentages an unconditional whole-model residence fraction.

## New within-process check

| Request history | Decode tok/s | Expert-cache hit rate | First token,s | Total,s |
|---|---:|---:|---:|---:|
|photo-initial-warmed|65.3|97.0%|0.412|4.309|
|interleave-python|40.4|80.4%|0.987|6.577|
|interleave-html|42.3|82.9%|0.914|6.940|
|photo-after-interleave|49.8|89.5%|0.486|5.607|
|photo-immediate-repeat|57.5|95.7%|0.290|4.717|

The photosynthesis rows all generated256tokens and reused22inputtokens. Python ended naturally at227tokens;HTML generated256. The controller initially rejected the shorter Python answer,then continued the remaining three requests without repeating any. This is captured in summary.json. Interleaving reduced the photosynthesis rate65.3to49.8;immediate repetition increased it to57.5,with cache-hit changes97.0→89.5→95.7%. Even the current build's unrelated Python/HTML prompts ran40.4/42.3tok/s. Historical mixed prebuilt Python r2was40.4andHTML r1/r2were42.2/42.7;these are descriptive,not fully controlled comparisons.

## Actual build differences

- Prebuilt manifest identifies source06698c674673,CUDA13.0,portable=true,SM75/86/89/120. ELF compiler comment reportsGCC11.4.0.
- Local sourceHEADffa80d73133e,CUDA13.4,GCC15.3.0,Release-O3,STRATA_PORTABLE=OFF,GGML_NATIVE=ON,SM75/120. Generic CPU host code uses-O3;explicit AVX2expert code uses-mavx2/-mfma/-mf16c;ggml CPU objects use-march=native. Both binaries' startup says AVX2expert kernels on this CPU,not AVX512.
- No upstream differences between the manifest commit and localHEAD in the checked generic Qwen engine code paths or CMakeLists. Changes elsewhere concern DeepSeek/separate split engine/app. Our local CUDA handoff patch exists but is disabled in this process.
- Actual GPU expert-cache capacity is11490prebuilt versus11488local,so extra cache capacity cannot explain the improvement. Stage boundaries11/27/33 and all model runtime settings match.
- Plain ldd resolves each binary's defaults to different library directories,but the actual running service has explicit library paths and maps its CUDA runtime/cuBLAS from the same configured NVIDIA Python-package directory. Therefore plain ldd alone does not establish a changed runtime library caused the improvement. Historical process maps were not retained.

## Conclusion and limits

The evidence supports adaptive expert-cache history as a major explanation of the apparent build speedup. It reproduces a large speed swing in the same running executable,and the cold local photosynthesis run was41.7tok/s versus historical prebuilt44.9. We have not measured an isolated compiler/toolkit benefit. Toolchain/native differences may still contribute but cannot be assigned a percentage here. Request ordering,changing output tokens and speculative choices,GPU clocks and CPU scheduling also vary. The previous4%patch-on/off difference remains a one-sample observation with different cache histories,not an established patch gain.

No old-binary reload,alternating-build controlled benchmark,CUDA kernel assembly comparison,or compiler-specific rebuild was performed. Existing binary performance cannot be proven equal or different from these short samples. No code fix or new tuning setting was applied. Original LegalReasonBench remains paused. Saved artifacts include rawSSE/request/response files under`build-speed-mixed-prompt-check`,expert-cache logs,build metadata,and exact configurations.

