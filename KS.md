# KS fork of hrx-system

This fork carries the changes that the KS platform's inference server needs on top of upstream
[ROCm/hrx-system](https://github.com/ROCm/hrx-system). The server runs Inkling-2-Mini on `loom-serve` (AMD Strix Halo,
`--device=amdgpu`). Upstream's [README](README.md) describes Loom itself; this file covers only the fork.

The build scripts, packages, regression suite, measurements and operating notes are in the separate `ks-loom`
workspace (on the Strix box at `~/projects/ks/ks-loom`). This repository is its `hrx/` checkout. That workspace's
`STATUS.md` is the authority on what is live.

## Branches

| Branch | What |
|---|---|
| `ks` | Deployment branch: upstream `main` as of the last sync, plus the KS commits, plus merged `ks-*` PRs. |
| `ks-*` | One change each, merged into `ks` by pull request. |
| `main` | An old copy of upstream `main`. It is not maintained; compare against `upstream/main` instead. |

Remotes in `ks-loom/hrx`: `origin` = this fork, `upstream` = ROCm/hrx-system.

## What is live

As of 2026-12-30, live `loom-ks` runs `ks` head through PR #11. The current state is in `ks-loom/STATUS.md`.
Before deploying a later `ks` head, run the checks in [Before a deployment](#before-a-deployment).

## KS changes

The first eight were originally patch files in `ks-loom` (`server/patches.series`). Since the 2026-12-12 upstream
merge each is one commit on `ks`.

| Change | Commit / PR | What it does |
|---|---|---|
| logprobs | 7da93a926e | OpenAI-style `logprobs` / `top_logprobs` on chat completions (logits-row readback). |
| batching | e7fa17dc3c | Radix-tree prefix cache: shared-prefix capture boundaries, LRU-leaf eviction, root pinning, `LOOM_PREFIX_BUDGET_MB` byte budget, adapter-keyed lookup. |
| hotswap | a215c24766 | LoRA adapter pool with `/v1/adapters/{load,unload,list}`. The prefix cache keys on adapter content. |
| continue_final | 1f3c13f52b | `continue_final_message`: continue the last assistant message instead of opening a new one. |
| grammar | 3799e1bb46 | Grammar-constrained structured outputs for KS's EBNF subset. |
| shared_weights | ea5d8b3630 | Chat and decision models in one process with the weights resident once (`LOOM_SHARED_WEIGHTS=1`). |
| thinking_budget | 46da46338a | Caps the tokens spent inside a thinking message. |
| loop_guard | a88b2da490, f93b59264d | Detects copied runs in a reply, redraws the repeating token, and ends runaway replies (`LOOM_LOOP_GUARD`). |
| prefix-cache capture fix | 6a6ad28b80 | Upstream's epoch planner no longer runs past a capture boundary, so shared prefixes are captured again. |
| Vulkan lowering (NVIDIA seat) | PRs #1-#4 | SPIR-V `fmaf`, strict `sqrtf`/`rsqrtf`, guarded `scf.select` index facts, GLSL `Fma` fallback. |
| weight staging order | PR #5 | Queues the staging dealloca after its last producer (`runtime/parameter/weights.c`, shared with AMD). |
| Vulkan prefill tests | PR #6 | Target tests for portable (non-cooperative-matrix) fragment lowering. |
| prefill progress | PR #7 | SSE comments during long prefills on streamed requests, so idle-timeout proxies keep the connection. |
| Vulkan AMD guard | PR #8 | `loom-serve` refuses Vulkan on an AMD GPU (the seat package hangs RADV). |
| JSON keepalive | PR #9 | Opt-in keepalive whitespace for long non-streamed requests behind idle-timeout proxies. |
| disk prefix tier | PR #10 | Writes prefix-cache endpoints through to disk and reloads them after restarts or eviction (`LOOM_PREFIX_DISK_DIR`, `LOOM_PREFIX_DISK_TAG`, `LOOM_PREFIX_DISK_MB`). See `ks-loom/prefixdisk/RESULTS.md`. |
| conversation cache | PR #11 | A conversation reuses its own earlier steps: row reuse keyed by adapter, and one prefix endpoint at the tail of each conversation (`LOOM_PREFIX_TAIL_MB`, default 1024). The ks-chat package marks replies reusable; such a package must not run on a build without this change. See `ks-loom/STATUS.md`. |

KS code is marked in the source with `batching/:`, `KS ...:`, `hotswap:` or `KS prefix_disk:` comments.

## Building and running

Build from `ks-loom`, never in place here:

```sh
cd ~/projects/ks/ks-loom
server/build.sh --tree hrx               # or --tree hrx-worktrees/<branch>
server/build.sh --tree hrx --out server/ks-<name>  # a separate build tree for a candidate
```

`server/ops/run_loom.sh ks` starts the live configuration: chat on :8175 and decision on :8176, with
`--pool_backing=fixed` and shared weights. The user unit `loom-ks.service` runs it. `server/ks` is a symlink to the
live build, so switching builds or rolling back is a symlink change plus a restart. The steps for each deployment
are in `ks-loom/STATUS.md`.

## Making a change

1. Branch `ks-<topic>` from the commit you intend to deploy, in a worktree under `ks-loom/hrx-worktrees/`.
2. Build it into its own `server/ks-<topic>`. Test it on a spare port (e.g. 18175 or 8190), never on 8175/8176.
3. Open a pull request against `ks`, then merge it.
4. Record what was checked and how to roll back in `ks-loom/STATUS.md`.

## Upstream sync

1. In `ks-loom/hrx`: `git fetch upstream`, then merge `upstream/main` into a `ks-sync` branch made from `ks`.
2. Build into `--out server/ks-next`.
3. Run `regress/check.py` for chat and lora **with speed**, plus a prefix-cache timing test. The 12-12 merge broke
   cache hits without failing a `--no-speed` regress run.
4. If the checks pass, fast-forward `ks` to `ks-sync` and rebuild live.

Upstream numerics changes can move near-tie outputs. Re-record the baselines only with the owner's OK, and keep the
old ones.

## Before a deployment

- `regress/check.py` for chat, lora and decision.
- Speed on a quiet GPU. The regress speed probe discards blocks while another `loom-serve` (e.g. live) uses the GPU.
  Otherwise use an interleaved A/B against the current build on a spare port.
- A prefix-cache hit check: an identical ~1.4k-token prompt should report `cached_tokens` from the third call.
- `prefixdisk/golive.py` before and after the switch: chat logprobs and decision probabilities must stay
  bit-identical.
