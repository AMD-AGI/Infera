#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# ============================================================================
#  EDIT THIS FILE. Nothing else in this kit needs changing for your site.
# ============================================================================
#
# Sourced by every script in engine/. Any variable can be overridden from the
# environment for one invocation, e.g. `SIM_ACCEPT_LEN=3.33 bash engine/up.sh`.
# Everything runs on one 8-GPU node: prefill on GPUs 0-3, decode on GPUs 4-7.

# ---------------------------------------------------------------------------
# 1. Site
# ---------------------------------------------------------------------------
# This node's IP (engines, router and clients all bind to it).
export NODE_IP="${NODE_IP:-<node-ip>}"

# GLM-5.2-MXFP4 weights (bind-mounted read-only, also the router's tokenizer).
export MODEL="${MODEL:-<weights-dir>}"
export SERVED_MODEL="${SERVED_MODEL:-glm5.2-mxfp4}"

# Infera vLLM image built from deploy/docker/Dockerfile.vllm.glm52 (README "Image").
export IMAGE="${IMAGE:-<infera-vllm-glm52-image>}"

# Scratch directory: per-run logs and results (runs/), the InferenceX checkout
# and the AgentX / GSM8K client caches (cache/).
export WORK_DIR="${WORK_DIR:-<scratch-dir>}"

# KV transfer: Mooncake RDMA, also between the two engines of this one node
# (never HIP IPC), over these NICs. List the NIC nearest each GPU, in GPU order
# 0..7: the first four serve host buffers on socket 0, the last four socket 1.
export RDMA_DEVICES="${RDMA_DEVICES:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}"
export MC_GID_INDEX="${MC_GID_INDEX:-1}"

# How the KV caches are registered with the NICs; depends on the amdgpu driver
# (README "KV registration", engine/check_node.sh prints what this node has):
#   GEM=1  KV in amdgpu GEM buffer objects, registered through dma-buf
#          (amdgpu 6.19 with or without peer memory; 6.16 without peer memory)
#   GEM=0  plain hipMalloc KV registered through peer memory (amdgpu 6.16 with
#          a peer-memory client)
export GEM="${GEM:-1}"

# ---------------------------------------------------------------------------
# 2. Engines
# ---------------------------------------------------------------------------
# Forced MTP acceptance length on the decode. Empty = real acceptance, the only
# mode whose output is correct: use it for smoke.sh and eval.sh. 3.33 is
# InferenceX's golden value for MTP_N=4 (the AgentX reference numbers).
export SIM_ACCEPT_LEN="${SIM_ACCEPT_LEN:-}"
# MTP draft tokens on both engines. With SIM_ACCEPT_LEN set it must be the
# golden value for this length: 4 -> 3.33, 5 -> 3.61, 6 -> 3.78.
export MTP_N="${MTP_N:-4}"

# Tokens one held request is worth when the router picks a decode DP rank
# (--decode-request-weight). 125000 while the decode is saturated (C128 and
# up), 1000000 below: README "Reference numbers".
export DECODE_REQUEST_WEIGHT="${DECODE_REQUEST_WEIGHT:-125000}"

# Prefill CPU KV tier (vLLM OffloadingConnector, LRU), bytes. Needs that much
# free host memory on top of the engines'.
export CPU_KV_BYTES="${CPU_KV_BYTES:-1900000000000}"

# Extra flags, space-separated, appended last.
export PREFILL_EXTRA_ARGS="${PREFILL_EXTRA_ARGS:-}"
export DECODE_EXTRA_ARGS="${DECODE_EXTRA_ARGS:-}"
export ROUTER_EXTRA_ARGS="${ROUTER_EXTRA_ARGS:-}"

# ---------------------------------------------------------------------------
# 3. Benchmarks
# ---------------------------------------------------------------------------
# AgentX client concurrency (agentx.sh only; the engines do not depend on it).
export CONC="${CONC:-152}"
# GSM8K request concurrency (eval.sh). InferenceX runs the eval at the
# curve's highest benchmark concurrency.
export EVAL_CONC="${EVAL_CONC:-152}"

# ---------------------------------------------------------------------------
# 4. Ports and names
# ---------------------------------------------------------------------------
# CHECK THESE ARE FREE (`ss -lnt`). vLLM also takes ports of its own for the
# decode's DP coordination (DP_RPC_PORT and up).
export ETCD_PORT="${ETCD_PORT:-24701}"
export ETCD_PEER_PORT="${ETCD_PEER_PORT:-24702}"
export ROUTER_PORT="${ROUTER_PORT:-28300}"
export PREFILL_PORT="${PREFILL_PORT:-27201}"
export DECODE_PORT="${DECODE_PORT:-27301}"
export BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-28398}"
export DP_RPC_PORT="${DP_RPC_PORT:-29620}"

export ETCD_IMAGE="${ETCD_IMAGE:-quay.io/coreos/etcd:v3.5.14}"
# Container name prefix: <CTR>-etcd, -prefill, -decode, -router, -agentx, -eval.
export CTR="${CTR:-glm52_p4d4}"
