# a12 token parity investigation

Status updated 2026-11-24: the diagnostic and correction-validation executions
succeeded, but **full-model token parity still fails; the complete inference
issue is not fixed or accepted**. The correction passed 33 CPU tests and all
14 tests in the allocated B300 kernel/contract run. All 32 samples were then
validated with exact free-running token comparisons: no-cache, Triton pooling,
and the combined mode still fail on five samples each; last-token projection
passes all 32. The Triton mismatch set changed, so this is not an improvement
claim or a basis for selecting a favorable run. All reference outputs still
match the immutable historical reference.

The exact diagnostic Job and Pod below completed successfully at
2026-11-23 16:07:30 Asia/Shanghai, with exit code 0. All 128 paired reference
sequences (32 samples across four modes) matched the archived reference.
No-cache, Triton pooling, and the combined candidate each reproduced five
sample mismatches; last-token projection reproduced none.

The first preparation difference in both Triton modes is the pooled tensor
entering the projection. Vision and gate outputs agree. The old Triton output
was contiguous `[N,G*G,C]`, while reference pooling has channel-major storage
viewed as `[N,G*G,C]`. An identical-value BF16 CPU replay confirms that changing
only these strides changes the projection output. CPU operator tracing shows
the reference's first Linear uses `matmul/mm` followed by `add_`, whereas the
contiguous input takes fused `addmm`. Pooling-only tolerance tests had missed
this downstream rounding difference.

The candidate kernel now allocates channel-major output and writes to the
corresponding addresses directly. It keeps the original reduction arithmetic,
reference path, and explicit Triton execution, with no fallback. CPU regression
is 33 passed / one CUDA test skipped, including a layout/projection regression.
New CUDA checks cover actual kernel output strides as well as numerical values.
The independently frozen functional validation uses all original samples and
records exact free-running token equality; it is not a latency measurement.
It demonstrates that preserving layout alone is insufficient. For example,
sample `llava:1ce15708d7785ecc20785c68` still has nine unequal BF16 pooled
entries; the resulting projector differences drop from 78,865 to 775 elements,
but token equality still fails. Residual reduction arithmetic must be addressed
explicitly, without relaxing the gate or hiding a fallback.

No-cache preparation matches exactly. Its first observed decode difference
was the first layer's attention output projection, while the observed final-token
Q/K/V projection outputs still match. The refined observer now confirms the
input to this projection already differs, locating the boundary inside the
attention computation. Full historical K/V, masks and kernel-path comparisons
are still needed to establish its precise cause. No-cache remains unresolved;
its failure has not been relabelled as a success or assigned a tolerance.

The correction's current continuation is
`evidence/parity-fix-20261124-v1/CONTINUATION_STATE.json`.

The immutable a12 measurements failed exact token comparison for no-cache,
Triton pooling, and their recorded combination. Last-token projection alone
passed. No historical measurement, comparison receipt, accepted weight, or
token equality requirement has been changed.

The new `parity_diagnostic.py` observer runs paired paths on the same input and
the same reference-generated prefix. It records the final position of each
language activation, indexed by recurrent invocation, as well as vision,
gate, pooled projection input, projector output, and full vocabulary logits.
Exact tensor differences, top-token margins, and ties are descriptive evidence;
no numeric tolerance replaces the original exact-token gate. Unequal
preparation tensors and the first differing token's activations are saved
losslessly. CPU copies and hooks make these runs unsuitable for latency claims.

The standalone runner `scripts/operations/diagnose_frozen_parity.py` binds the
archived reference plan and requests by SHA-256. It checks all original source,
sample, media, and checkpoint bytes. Checkpoint relocation into private Pod
scratch is explicit. All 32 original samples and four candidate modes are
retained, with one diagnostic pass and no retry-to-pass selection. A reference
that differs from the historical tokens is reported rather than replaced.

CPU validation: 32 tests passed and one CUDA test was skipped. After adding
the observation of the projection input, all six observer tests passed again.
A small model using the pinned native Ouro code also preserved the reference
generation and removed its hooks cleanly. In that FP32 CPU model, cached and
uncached paths had small activation differences beginning at the first
layer's query projection after prefill, without a token mismatch. This proves
the observer can expose arithmetic differences; it does **not** establish the
cause of the full-size BF16 a12 failure.

The GPU diagnostic is a separate finite job, not a training restart:

- Job: `jinhaopeng-dpvlm-parity-diagnostic-20261123-a1`
- Job UID: `25b36b3f-bece-47b5-848f-35112be6708c`
- Pod UID: `b7628ddf-6b7f-4ce6-a868-cfa7c3011e9d`
- Cluster/queue/priority: `ali-gpu/stream/normal`, one eight-B300 node;
  the inference comparison uses device 0.
- Request SHA-256: `caff27201617946ba2327f1399acdd9c5e61de8fcf13ecced1998eaa08195a67`
- Initial server-admitted status was Pending. It subsequently ran and
  succeeded at the exact completion time above.
- Time limit: 3600 seconds. Persistent output and logs are retained in the
  dedicated diagnostic directory. The checkpoint is restored only to the
  new Pod's ephemeral volume; all original recovery sources remain intact.

Evidence and exact continuation are in
`evidence/parity-diagnostic-20261123-v1/CONTINUATION_STATE.json`.
The recurring heartbeat remains paused at the user's request. Inspect this
exact job and any terminal receipts before taking further action; never submit
a duplicate diagnostic while it is Pending or Running.

Next: validate the layout correction on the entire frozen input set and
isolate the remaining no-cache attention difference. Do not
rewrite the historical negative result or claim that CPU validation fixes the
B300 BF16 inference failure.

### Reference-order correction and attention boundary diagnostic (v2)

The new candidate replaces the direct Triton tree reduction with an explicit
hybrid algorithm: Triton multiplies states and weights in FP32; PyTorch then
runs the same normalized-bin separable FP32 matmuls and division as the
reference. Intermediate and output strides match the reference. The default
model, weights, reference generation, and historical measurements remain
unchanged. The API selector remains `triton` for compatibility; launch metadata
names `hybrid_triton_pointwise_torch_separable_matmul` and `fully_fused=false`.
This is an algorithm change, not a fallback, and inherits no earlier speed claim.
The microbenchmark profiler resolves the actual kernel name from its launch
metadata instead of requiring the removed reduction kernel's name.

GPU contracts now require exact FP32 pooled values, identical strides, and
exact projected outputs for FP32/BF16, uneven overlapping bins, channel tails,
and the actual model shape. CPU validation before submission: 38 passed, one
real GPU test skipped. Full model acceptance still requires all 32 original
sample outputs to match the historical reference; teacher-forced diagnostics
cannot stand in for free-running validation.

For no-cache, at the first decode step the observer captures layer 0,
recurrence 0's actual post-RoPE, post-cache-assembly SDPA inputs: last query,
complete key/value history, effective last-query additive mask, and output.
It records shapes, strides, scaling, dropout, GQA/causal flags and the selected
SDPA operator. All captured tensors are saved losslessly. The wrapper invokes
the original function once with unchanged arguments and returns its output;
it changes no attention backend or precision. Unit tests establish transparent
observation, cleanup on error, and detection of altered historical keys or an
incorrect single-query causal mask. This boundary scope does not prove all
later layers/calls equal.

This is a separately frozen, finite validation job in
`evidence/parity-fix-20261124-v2/`; it does not resume periodic monitoring or
training. Read its exact continuation/terminal evidence before another attempt.

### Deployment recovery, 2026-11-26

The v2 Job and Pod were no longer present and no new GPU logs/receipts were
available. Inspection exposed a separate concrete deployment defect: the v2
container's writable attempt path was backed by the v1 host directory. This
would expose old source/log files and invalidate startup. It does not establish
why the Kubernetes objects disappeared; no deletion event is available.

The v3 attempt explicitly maps the new host directory to the new container
path. A reusable preflight validates that mapping, the working/Python paths,
read-only shared mounts, queue, priority and GPU count; it also validates the
server-admitted spec. Four regression tests pass, including rejection of the
old-host/new-container mismatch. The worker verifies source and request hashes
before writing, then writes durable bootstrap, GPU-test and process-exit
receipts. The development host mounts CPFS `/base2/jinhaopeng` at `/home/jinhaopeng`;
GPU workers expose that CPFS tree under `/mnt/vepfs/base2/jinhaopeng`.

The functional diagnostic always computed on GPU 0. It now reserves one B300
instead of eight, with 16 requested CPU cores and 128 GiB requested memory.
The frozen request explicitly declares that allocation. This run makes no
latency or exclusive-node claim. Original samples, BF16 precision, checkpoint,
reference implementation and exact token criterion are unchanged.

The v3 task started successfully on 2026-11-26 at 16:19 Beijing, and its 14
real GPU/contract tests passed. Full model verification was still running at
this update. Its exact continuation is
`evidence/parity-fix-20261126-v3/CONTINUATION_STATE.json`.

The v3 job completed at 2026-11-26 16:32:54 Beijing with all 128 paired
sample/mode records. Hybrid pooling, last-token projection, and their combination
each passed 32/32 free-running exact-token checks; the old no-cache algorithm
still failed the same five samples. All 128 reference sequences matched history.
At the first decode/layer-0/recurrence-0 boundary, all 32 samples had identical
Q-last, complete K/V history and effective last-query masks, but different
cuDNN attention outputs. One prespecified first-sample tensor counterfactual
reproduced both original outputs exactly: unifying K/V or all tensor layouts
alone did not change the full-query result, while a single-query call reproduced
the cached result. This isolates the first observed arithmetic boundary; it
does not assert that every later layer or operation has been independently
causally explained. See the preserved `attention-counterfactual/COMPLETE.json`
in the remote v3 evidence directory.

### Stateless partitioned recomputation candidate (v4)

The v4 candidate still recomputes every full prefix and passes `use_cache=False`
and `past_key_values=None` to the native backbone. Its thread-local
`TorchFunctionMode` partitions linear projections into the original prompt
and each generated position. SDPA recomputes the prompt causally, then each
later query against its recomputed prefix K/V with the cached reference's
single-query layout. No tensor or KV cache is retained across decoding steps;
reference logits/tokens are not read by free-running generation. This is a
changed uncached algorithm and cost, not a new result for the old timing run.
Training and cached-reference calls never enter this mode. Unsupported
non-square, masked, or dropout attention fails visibly.

CPU validation: 42 tests passed, one real GPU test skipped, plus four deployment
contract tests. The generation-tail test now counts generation concatenations
separately from necessary internal partition assembly; EOS, token budget,
embedding lookup and native forward-call checks remain intact. A small model
using the pinned native Ouro implementation in BF16 matched every observed
activation and free-running token across cached and partitioned recomputation.
This is not production B300 acceptance. The separately frozen v4 single-B300
job started on 2026-11-26 at 16:34:54 Beijing; see
`evidence/parity-fix-20261126-v4/CONTINUATION_STATE.json` for its latest result.


### RMSNorm boundary correction and v5 validation

The v4 candidate removed the first SDPA discrepancy but still failed sample 6
(`llava:8aeccc0ddab5876fa1175ccb`), first differing token index 12. A separately
frozen five-token teacher-forced diagnostic isolated step 4, layer 8,
`post_attention_layernorm_2#2`: identical RMSNorm inputs produced 23 different
BF16 output elements. Single-row versus full-row FP32 means were
`1.4175748219713569e-05` and `1.4175750038702972e-05`. Partitioning only the mean
reduction eliminated all 23 differences. The saved reference and candidate
output tensor hashes also match the original v4 failure record exactly.

After preserving that boundary, v4 was intentionally stopped at 16:49:15 Beijing
on November 26. Its runner recorded exit -15; the exact Job/Pod reached Failed.
It retained 24 records per mode with one no-cache mismatch, not a completed
32-sample acceptance. Its sources, outputs, stop identity and negative
counterfactual are preserved; this candidate must not be restarted.

The v5 correction also partitions RMSNorm's last-dimension FP32 mean by the
original prompt and each decoded row, inside the same uncached thread-local
scope. It changes neither dtype nor weights, reference outputs or the exact
token gate. CPU tests passed (43, with the allocated-GPU test skipped), and the
small native Ouro BF16 model again matched observed activations and tokens.
The real saved RMS boundary is an additional mandatory GPU regression.

A separately frozen v5 single-B300 validation started at 16:54:16 Beijing.
It performs one fresh cached-reference and one corrected uncached free-running
generation on each of all 32 original samples, with the original 16-token/EOS
protocol and historical token sequences. No teacher-forced output substitutes
for this acceptance. Previously accepted cached optimization modes from v3 are
SHA-pinned and reused. This validates functionality only; both changed pooling
and uncached algorithms require new latency/cost measurements.


The v5 full-model check completed successfully at **2026-11-26 17:00:52 Beijing**
(exit 0; Job succeeded at 17:00:53). All **32/32** uncached free-running outputs
matched the unchanged historical reference exactly, including original failing
samples; all 32 freshly generated cached references also matched history.
The 20 allocated-GPU regressions passed, including exact reproduction of the
old RMSNorm discrepancy and exact corrected output. The acceptance combines
v5's no-cache result with v3's 32/32 last-token, hybrid-pool and combined-mode
results; it does not imply those cached optimizations were rerun in v5.

The receipt is `evidence/parity-fix-20261126-v5/FUNCTIONAL_ACCEPTANCE.json`.
Job UID: `eea0bd32-0438-4752-8a20-0da2c6d08815`.
Pod UID: `aaa7b8d0-7c8f-45cf-a71b-1e1f3a30b27b`.
Request SHA256: `53fc55b4539d0fee9727aec85265bce49681dac484084c56c5d13c40aa6c3ec0`.

This closes the frozen functional token-parity defect. It does not convert
original failed measurements into valid latency results. Training has not been
restarted, the remaining scientific suite and migration are not declared
complete, and the user-paused automation remains paused. Preserve v3/v4/v5
sources, negative results, checkpoints and logs for subsequent frozen work.
