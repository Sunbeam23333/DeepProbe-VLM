#!/usr/bin/env python3
"""Execute a separately frozen a12 diagnostic, without changing old receipts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from deepprobe_vlm import benchmark_latency as latency


def execute(request, output):
    # The request pins the old input protocol and the new observation code.
    for row in request['diagnostic_sources']:
        latency.verify_pin(row)
    old_path = latency.verify_pin(request['reference_plan'])
    old = latency.validate_plan(json.loads(old_path.read_text()))
    latency.require(old['cache'] and old['implementation'] == {
        'last_token_logits': False, 'pool_backend': 'reference'}, 'reference mode changed')
    full_modes = ['no_cache', 'last_token', 'triton_pool', 'both']
    focused = request.get('scope') == 'no_cache_only_after_pool_acceptance'
    latency.require(request['modes'] == (['no_cache'] if focused else full_modes), 'unfrozen diagnostic scope')
    if focused:
        prior = json.loads(latency.verify_pin(request['prior_pool_acceptance']).read_text())
        for mode in full_modes[1:]:
            rows = [r for r in prior['results'] if r['mode'] == mode]
            latency.require(len(rows) == 32 and all(r['exact_free_running_parity'] and r['historical_reference_matches'] for r in rows), 'prior cached-mode acceptance missing')
    reference_requests = latency.verify_pin(request['reference_requests'])
    expected = {}
    for line in reference_requests.read_text().splitlines():
        row = json.loads(line)
        latency.require(row['plan_sha256'] == request['reference_plan']['sha256'], 'old request plan mismatch')
        sample = row['sample_id']
        ids = row['generated_token_ids']
        latency.require(sample not in expected or expected[sample] == ids, 'historical reference was not deterministic')
        expected[sample] = ids
    latency.require(set(expected) == {r['sample_id'] for r in old['samples']}, 'historical sample coverage mismatch')
    output = latency.safe(output)
    output.mkdir(exist_ok=False)
    latency.write_json(output / 'INTENT.json', {'request': request, 'automatic_retry': False,
                       'latency_acceptance': False, 'historical_receipts_modified': False})
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')
    import torch
    from safetensors.torch import save_file
    from transformers import AutoImageProcessor, AutoTokenizer
    from deepprobe_vlm.data import MultimodalCollator, VideoManifestDataset
    from deepprobe_vlm.modeling import DeepProbeVLM
    from deepprobe_vlm.parity_diagnostic import diagnose_pair

    latency.require(os.getuid() == 83980, 'wrong execution identity')
    latency.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA required')
    visible_devices = request.get('visible_devices', 8)
    latency.require(type(visible_devices) is int and visible_devices in (1, 8), 'unsupported diagnostic allocation')
    latency.require(torch.cuda.device_count() == visible_devices, 'visible GPU allocation mismatch')
    props = torch.cuda.get_device_properties(0)
    latency.require(props.total_memory > 250 * 1024 ** 3 and props.major == 10, 'B300 hardware gate failed')
    torch.cuda.set_device(0)
    torch.manual_seed(17); torch.cuda.manual_seed_all(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    latency.write_json(output / 'RUNTIME.json', {
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu_name': props.name,
        'gpu_uuid': str(getattr(props, 'uuid', 'unavailable')), 'measured_devices': 1,
        'visible_devices': torch.cuda.device_count(), 'diagnostic_not_timing': True,
        'exclusive_node': False, 'allocation_from_request': visible_devices,
        'no_cache_algorithm': request.get('no_cache_algorithm', 'full_prefix'),
        'dtype': 'bfloat16', 'tf32': False})

    # Model bytes are restored into this Job's private ephemeral volume only.
    checkpoint = latency.safe(request['checkpoint_destination'])
    latency.require(checkpoint == Path('/deepprobe-scratch/parity-checkpoint'), 'unexpected restore destination')
    checkpoint.mkdir(exist_ok=False)
    import configparser
    import oss2
    config = configparser.ConfigParser()
    config.read('/home/jinhaopeng/.ossutilconfig')
    credentials = config['default']
    bucket = oss2.Bucket(oss2.Auth(credentials['accesskeyid'], credentials['accesskeysecret']),
                        'https://oss-cn-wulanchabu-internal.aliyuncs.com', 'ss-devbox-stream',
                        connect_timeout=60, enable_crc=True)
    prefix = request['checkpoint_oss_prefix']
    latency.require(prefix.startswith('jinhaopeng/Paper/DeepProbe-VLM/') and prefix.endswith('/'), 'unsafe OSS prefix')
    for pin in old['checkpoint']['files']:
        path = checkpoint / pin['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        key = prefix + pin['path']
        head = bucket.head_object(key)
        latency.require(head.content_length == pin['bytes'], 'checkpoint source size changed')
        bucket.get_object_to_file(key, str(path), headers={'If-Match': head.etag})
        latency.verify_pin(pin, checkpoint)
    plan = deepcopy(old)
    plan['checkpoint']['path'] = str(checkpoint)
    if 'candidate_source_files' in request:
        # A new correction is a separately pinned candidate. Never alter the
        # archived plan or silently validate a changed reference implementation.
        baseline_root = Path(request['baseline_source_root'])
        for pin in old['source_files']:
            latency.verify_pin(pin, baseline_root)
        candidate_pins = {r['path']: r for r in request['candidate_source_files']}
        latency.require(len(candidate_pins) == len(old['source_files'])
                        and set(candidate_pins) == {r['path'] for r in old['source_files']},
                        'candidate dependency coverage changed')
        changed = {r['path'] for r in old['source_files'] if candidate_pins[r['path']] != r}
        allowed = {'cuda_pool.py', '_triton_pool.py'}
        if request.get('no_cache_algorithm') in ('stateless_reference_partitioned_recompute_v1', 'stateless_reference_partitioned_recompute_v2'):
            allowed.add('modeling.py')
        latency.require(changed == allowed, 'unfrozen candidate source change')
        plan['source_files'] = request['candidate_source_files']
    plan['comparison_identity'] = latency.comparison_identity(plan)
    # Relocation is explicit and does not turn this into a replacement latency run.
    records = latency.verify_inputs(plan)
    latency.write_json(output / 'INPUTS_VERIFIED.json', {
        'original_plan_sha256': request['reference_plan']['sha256'],
        'checkpoint_destination': str(checkpoint), 'all_input_bytes_verified': True,
        'original_source_files': old['source_files'], 'executed_source_files': plan['source_files'],
        'historical_comparison_identity': old['comparison_identity']})
    model = DeepProbeVLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16).to('cuda:0').eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint / 'tokenizer', local_files_only=True, trust_remote_code=False)
    processor = AutoImageProcessor.from_pretrained(checkpoint / 'image_processor', local_files_only=True, use_fast=False)
    dataset = VideoManifestDataset(records, processor, model.deep_config.num_frames, plan['media_root'])
    collator = MultimodalCollator(tokenizer, num_visual_tokens=model.deep_config.num_visual_tokens,
                                 max_text_tokens=model.deep_config.max_text_tokens, include_answer=False)
    summary = []
    for index, record in enumerate(records):
        with torch.inference_mode():
            batch = {k: v.to('cuda:0') for k, v in collator([dataset[index]]).items()}
        for mode in request['modes']:
            stem = f'{index:02d}-{mode}'

            def save_boundary(label, reference, candidate):
                # Persist unequal boundaries losslessly; equal tensors already
                # have shape/dtype/SHA proofs in the report. Always keep logits.
                values = {}
                for key in reference:
                    if label == 'sdpa-first-decode' or key == 'logits' or not torch.equal(reference[key], candidate[key]):
                        values['reference.' + key] = reference[key].contiguous()
                        values['candidate.' + key] = candidate[key].contiguous()
                if values:
                    save_file(values, str(output / (stem + '-' + label + '.safetensors')))

            if request.get('validation_kind') == 'free_running_only':
                latency.require(focused and mode == 'no_cache', 'functional-only scope must be frozen no-cache verification')
                from deepprobe_vlm.parity_diagnostic import MODES
                reference_ids = model.greedy_generate(**batch, max_new_tokens=16,
                    eos_token_id=tokenizer.eos_token_id, **MODES['reference'])[0].cpu().tolist()
                candidate_ids = model.greedy_generate(**batch, max_new_tokens=16,
                    eos_token_id=tokenizer.eos_token_id, **MODES[mode])[0].cpu().tolist()
                first = next((i for i in range(max(len(reference_ids), len(candidate_ids)))
                              if reference_ids[i:i+1] != candidate_ids[i:i+1]), None)
                result = {'status': 'FROZEN_FREE_RUNNING_CHECK_COMPLETE', 'teacher_forced': False,
                    'sample_id': record['sample_id'], 'mode': mode, 'first_token_difference': first,
                    'reference_token_ids': reference_ids, 'candidate_free_running_token_ids': candidate_ids,
                    'historical_reference_token_ids': expected[record['sample_id']],
                    'historical_reference_matches': reference_ids == expected[record['sample_id']],
                    'exact_free_running_parity': candidate_ids == expected[record['sample_id']],
                    'latency_acceptance': False, 'no_cache_algorithm': request['no_cache_algorithm']}
                latency.write_json(output / (stem + '.json'), result)
                row = {k: result[k] for k in ('sample_id', 'mode', 'first_token_difference',
                       'historical_reference_matches', 'exact_free_running_parity')}
                summary.append(row); print(json.dumps(row), flush=True)
                continue

            result = diagnose_pair(model, batch, mode, max_new_tokens=16, eos_token_id=tokenizer.eos_token_id,
                                   save_boundary=save_boundary, observe_attention=request.get('observe_attention', False))
            result['sample_id'] = record['sample_id']
            result['historical_reference_matches'] = result['reference_token_ids'] == expected[record['sample_id']]
            # A changed reference is a diagnostic finding, never silently replaced.
            result['historical_reference_token_ids'] = expected[record['sample_id']]
            if 'candidate_source_files' in request:
                from deepprobe_vlm.parity_diagnostic import MODES
                # Exactly one prespecified free-running functional check per
                # sample/mode. Teacher-forced evidence alone is not acceptance.
                tokens = model.greedy_generate(**batch, max_new_tokens=16,
                                               eos_token_id=tokenizer.eos_token_id, **MODES[mode])
                result['candidate_free_running_token_ids'] = tokens[0].cpu().tolist()
                result['exact_free_running_parity'] = (
                    result['candidate_free_running_token_ids'] == expected[record['sample_id']])
            latency.write_json(output / (stem + '.json'), result)
            summary.append({k: result[k] for k in ('sample_id', 'mode', 'first_token_difference',
                                                 'historical_reference_matches')})
            if 'exact_free_running_parity' in result:
                summary[-1]['exact_free_running_parity'] = result['exact_free_running_parity']
            print(json.dumps(summary[-1]), flush=True)
    latency.write_json(output / 'COMPLETE.json', {'status': 'PAIRED_DIAGNOSTIC_COMPLETE',
                       'latency_acceptance': False, 'root_cause_proven': False, 'results': summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--request-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    latency.require(latency.sha(args.request) == args.request_sha256, 'diagnostic request changed')
    request = json.loads(args.request.read_text())
    latency.require(not args.output.exists(), 'diagnostic output already exists; never rerun in place')
    try:
        execute(request, args.output)
    except Exception as error:
        if args.output.is_dir() and not (args.output / 'FAILURE.json').exists():
            latency.write_json(args.output / 'FAILURE.json', {'error_type': type(error).__name__,
                               'error': str(error), 'automatic_retry': False, 'latency_acceptance': False})
        raise


if __name__ == '__main__':
    main()
