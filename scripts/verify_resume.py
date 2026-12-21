"""Compare trusted local reference/resumed checkpoints and exported inference weights."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model import CausalLM, ModelConfig
from training.bpb import load_tokenizer


def verify(reference, resumed, final_directory, pre_interruption_step=None):
    torch.set_num_threads(4)
    left = torch.load(reference, map_location='cpu', weights_only=False)
    right = torch.load(resumed, map_location='cpu', weights_only=False)
    for key in ('global_step', 'consumed_tokens', 'dataset', 'scheduler'):
        assert left[key] == right[key], key
    parameter_max_difference = max((left['model'][name] - right['model'][name]).abs().max().item()
                                   for name in left['model'])
    # BF16/SDPA CUDA backward is not promised to be bitwise deterministic.
    # Absolute bounds are explicit; data positions, counters and LR must be exact.
    assert parameter_max_difference < 5e-5, parameter_max_difference
    optimizer_differences = {}
    for field, bound in (('step', 0), ('exp_avg', 1e-5), ('exp_avg_sq', 1e-7)):
        difference = max((value[field] - right['optimizer']['state'][index][field]).abs().max().item()
                         for index, value in left['optimizer']['state'].items())
        optimizer_differences[field] = difference
        assert difference <= bound, (field, difference)
    assert left['optimizer']['param_groups'] == right['optimizer']['param_groups']
    before_difference = None
    if pre_interruption_step is not None:
        name = f'checkpoint-{pre_interruption_step:08d}.pt'
        before_left = torch.load(Path(reference).parent / name, map_location='cpu', weights_only=False)
        before_right = torch.load(Path(resumed).parent / name, map_location='cpu', weights_only=False)
        before_difference = max((value - before_right['model'][key]).abs().max().item()
                                for key, value in before_left['model'].items())
        del before_left, before_right
    model = CausalLM(ModelConfig(**right['config']['model']), initialize=False).eval()
    model.load_state_dict(right['model'])
    final = CausalLM.from_pretrained(final_directory)
    sp = load_tokenizer(final_directory)
    ids = torch.tensor([[sp.bos_id()] + sp.encode('中文语言模型测试')])
    with torch.inference_mode():
        logits = model(ids).logits
        actual = final(ids).logits
        assert torch.equal(logits, actual)
        log_probs = final.token_log_probs(ids)
        generated = final.generate(ids, max_new_tokens=2)
    return {'reference': str(reference), 'resumed': str(resumed),
            'global_step': right['global_step'], 'consumed_tokens': right['consumed_tokens'],
            'dataset_position': right['dataset']['position'], 'dataset_identity': right['dataset']['identity'],
            'scheduler': right['scheduler'], 'model_parameters_bitwise_equal': parameter_max_difference == 0,
            'model_parameters_max_abs_difference': parameter_max_difference,
            'optimizer_state_max_abs_differences': optimizer_differences,
            'pre_interruption_model_max_abs_difference': before_difference,
            'gpu_numerical_comparison_passed': True, 'exported_logits_bitwise_equal': True,
            'inference_logits_shape': list(actual.shape), 'token_log_probs_shape': list(log_probs.shape),
            'generation_extra_tokens': generated.shape[1] - ids.shape[1],
            'checkpoint_bytes': Path(resumed).stat().st_size,
            'final_directory_bytes': sum(p.stat().st_size for p in Path(final_directory).iterdir() if p.is_file())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference')
    parser.add_argument('resumed')
    parser.add_argument('final_directory')
    parser.add_argument('--pre-interruption-step', type=int)
    parser.add_argument('--output', default='reports/checkpoint-resume-verification.json')
    args = parser.parse_args()
    result = verify(args.reference, args.resumed, args.final_directory, args.pre_interruption_step)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
