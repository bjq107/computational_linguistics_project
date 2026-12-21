"""Compare eager/compiled loss, masked-target gradients and update on real course data."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', default='1')
    parser.add_argument('--compile-mode', default='default', choices=('default',))
    parser.add_argument('--output', default='reports/compiled-correctness.json')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '4')
    import torch
    from model import CausalLM, ModelConfig
    from training.config import load_config
    from training.dataset import OrderedTokenDataset
    from training.trainer import ensure_gpu_available, make_training_loss, make_optimizer

    ensure_gpu_available(args.gpu)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = load_config('configs/baseline.yaml')
    data = OrderedTokenDataset(config['data']['root'], 1024, config['data']['tokenizer_model'])
    x, labels = data.batch(list(range(8)))
    # Same dimensions as the benchmark, but a short sample exercises -100 labels.
    labels[-1, 512:] = -100
    x, labels = x.cuda(), labels.cuda()
    torch.manual_seed(config['seed'])
    model = CausalLM(ModelConfig(**config['model'])).cuda()
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    count = int(labels.ne(-100).sum())

    def execute(function):
        optimizer = make_optimizer(model, config['training'], torch.device('cuda'))
        for group in optimizer.param_groups:
            group['lr'] = 1.31072e-6
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            total = function(x, labels)
            loss = total / count
        loss.backward()
        gradients = {k: p.grad.detach().cpu().clone() for k, p in model.named_parameters()}
        assert all(torch.isfinite(g).all() for g in gradients.values())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        result = {'loss': loss.detach().item(), 'gradient_norm': norm.item()}
        del optimizer
        return result, gradients

    eager, eager_gradients = execute(make_training_loss(model))
    eager_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(initial)
    compiled, compiled_gradients = execute(make_training_loss(model, args.compile_mode))
    error_squared = sum((eager_gradients[k].double() - value.double()).square().sum().item()
                        for k, value in compiled_gradients.items())
    reference_squared = sum(value.double().square().sum().item() for value in eager_gradients.values())
    gradient_relative_l2 = (error_squared / reference_squared) ** .5
    max_weight_difference = max((eager_state[k] - value.detach().cpu()).abs().max().item()
                                for k, value in model.state_dict().items())
    loss_difference = abs(eager['loss'] - compiled['loss'])
    assert loss_difference < .005, loss_difference
    assert gradient_relative_l2 < .03, gradient_relative_l2
    assert max_weight_difference < 5e-6, max_weight_difference
    # Isolate the small mathematical kernel test from BF16 rounding differences.
    # In FP32 a small model must agree tightly, including gradients and masking.
    torch.manual_seed(7)
    small = CausalLM(ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=80,
                     num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                     max_position_embeddings=16)).cuda()
    small_x = torch.randint(0, 64, (2, 12), device='cuda')
    small_y = torch.randint(0, 64, (2, 12), device='cuda')
    small_y[-1, 6:] = -100
    expected = make_training_loss(small)(small_x, small_y)
    expected.backward()
    expected_grads = {k: p.grad.detach().clone() for k, p in small.named_parameters()}
    small.zero_grad(set_to_none=True)
    actual = make_training_loss(small, args.compile_mode)(small_x, small_y)
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    for name, p in small.named_parameters():
        torch.testing.assert_close(p.grad, expected_grads[name], atol=2e-5, rtol=2e-4)
    result = {'compile_mode': args.compile_mode, 'real_course_sequences': 8,
              'valid_targets': count, 'masked_targets': 512,
              'eager_bf16': eager, 'compiled_bf16': compiled,
              'loss_abs_difference': loss_difference,
              'gradient_relative_l2_difference': gradient_relative_l2,
              'one_update_max_abs_weight_difference': max_weight_difference,
              'acceptance_bounds': {'loss_absolute': .005, 'gradient_relative_l2': .03,
                                    'one_update_weight_absolute': 5e-6},
              'tiny_fp32_loss_and_all_gradients_close': True, 'passed': True}
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
