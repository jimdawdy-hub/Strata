# Experimental CUDA peer hand-off for layer-split stage boundaries

Written in-house on 2026-11-16/17, independently of upstream PR #7554 and issue #338
(we had not seen either at the time). This branch preserves the tested artifacts; the
patch is written against and validated on **0.2.1.2, commit `ffa80d73133ea5c548aefe57889a16e8085a938f`**,
not current main — it will not apply cleanly to newer trees without adjustment.

## What it does

`strata-cuda-peer-handoff.patch` (317 lines) adds an opt-in peer-to-peer path for the
stage-boundary activation hand-off in multi-GPU layer split:

- `STRATA_SPLIT_P2P=1` puts a boundary's payload in the receiving GPU's VRAM when CUDA
  peer access is available and a store-kernel correctness probe passes on that directed pair.
- Every other boundary keeps the existing mapped pinned-host path, so mixed topologies
  can use one linked pair.
- Unsupported pair, allocation failure, or probe mismatch falls back to host memory.
  A CUDA execution error aborts startup rather than being silently downgraded.
- Adds `strata-peer-handoff-check WRITER READER` (tests/core/peer_handoff_check.cpp) to
  probe a pair before loading a model.
- Covers both hand-off buffer sets used by `--pipeline-windows`; overlap flags stay in host memory.

## Test box

Four GPUs, one host, no NVLink anywhere (PCIe P2P only): 2x RTX 5060 Ti 16GB (SM120),
Quadro RTX 5000 16GB (SM75), Quadro RTX 4000 8GB (SM75). Driver 615.78.08 open kernel
module. GPU order [0,2,3,1].

## Measured (see handoff-latency.json, peer-probe.txt, topology.txt)

- The Quadro RTX 5000 <-> RTX 4000 pair is the only pair passing exact peer-copy probes
  in both directions on this box (they share a root complex at x16; GeForce pairs and
  cross-complex pairs fail `cudaDeviceCanAccessPeer`).
- 256 KiB hand-off component latency, GPU2 -> GPU3: 57.1 us host path -> 42.9 us peer path
  (-24.9%); reverse direction -18.7%.
- One live four-GPU Qwen3.8-Flash-Next smoke run (300 tokens) with the Quadro boundary
  switched to peer VRAM: 42.8 tok/s, TTFT 0.901 s — end-to-end functionality, not a
  measured speedup.
- Full-model paired A/B (300 warm-short runs, patched vs unpatched identical binaries)
  was deliberately deferred: activation payloads are small relative to expert-weight
  traffic in MoE decode, so the expected effect was under 1% on a per-copy basis.
  Upstream #7554's whole-round measurement (6-7% decode gain on 3x RTX 3090) suggests
  the round-level effect is larger than the per-copy arithmetic implied.

## Files

- `strata-cuda-peer-handoff.patch` — the patch itself
- `peer_probe.cu` — standalone can-access-peer + exact peer-copy probe per directed pair
- `handoff_latency.cpp`, `handoff-latency.json` — host-path vs peer-path 256 KiB round latency
- `peer-probe.txt`, `topology.txt`, `engine-version.txt` — raw probe output and environment

## Status

Superseded by upstream PR #7554 (`STRATA_SPLIT_CUDA_PEER`) in our view: build-time
opt-in, directed-pair probe at start with one-line reporting, whole-run host fallback,
and kernel-store-only design are all better than our env-var switch. We are standing
down our patch and will test theirs on merge. Comment on #338 if you want a mixed
SM75/SM120 four-GPU test report from this box.
