# Frozen token-parity repair, 2026-11-26

The original no-cache candidate disagreed with the historical reference on five
of 32 examples. The corrected stateless prefix recomputation matches all 32
exactly on B300; freshly generated cached reference outputs also match history.
It preserves BF16, the original checkpoint, inputs, 16-token/EOS protocol and
strict token equality. The no-cache path partitions linear, attention and
RMSNorm reduction operations by prompt and decoded row without retaining KV
across decoding steps. Hybrid pooling preserves reference reduction order and
layout; it is not a fully fused Triton reduction.

The no-cache acceptance is from v5. Last-token projection, hybrid pooling and
their combination each passed 32/32 in v3; these accepted results are reused.
The original failures remain archived. The 20 allocated-GPU regression tests
include a saved real RMSNorm failure boundary and its exact correction.

No new training weights were produced by this inference-code repair. The
accepted R4 checkpoint remains the same. These records do not accept new
latency/cost results, complete the scientific suite, or complete migration.
The changed algorithms require fresh performance measurements.

Repair archives and important assets are published in the
[ModelScope repository](https://modelscope.ai/models/JasonJin/DeepProbe-VLM/files),
under `releases/2026-11-26-parity-repair/`. Root-cause detail is in
[the operations report](../../../docs/operations/TOKEN_PARITY_DIAGNOSTIC_20261123.md).


## Publication verified

The ModelScope release contains 19 payload/manifest files (142,089,386 bytes),
all verified with complete GET/SHA256 readback. Its completion receipt and root
model card were also downloaded and verified. See
[the published paths and hashes](MODELSCOPE_PUBLICATION.json).

The release includes a direct 26.24 MB R4 projector download with provenance,
a 34.52 MB package of actual inputs (32 samples, 30 unique media files),
source archives and preserved failed/intermediate diagnostic evidence.
The projector is not a standalone full model. The 7.48 GB full R4 checkpoint's
20-file inventory matches the checkpoint used for the accepted repair, and its
full weights remain in verified migration shards.

The 420 critical existing shards (107,934,213,855 source bytes) were reconciled
against historical full-GET/SHA receipts and current remote sizes/hashes.
They cover seven accepted final checkpoints, checkpoint718, training manifests
and media, frame caches, base assets and evaluation results. This does not
complete the original 877-shard migration. No new training weights were created.
