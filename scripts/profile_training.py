"""Profile one full eager update after two warmup updates; not a throughput benchmark."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', default='2')
    parser.add_argument('--output', default='reports/speed-profile.txt')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    import torch
    from torch.profiler import profile, ProfilerActivity, record_function
    from training.trainer import ensure_gpu_available, make_optimizer
    from training.config import load_config
    from training.dataset import OrderedTokenDataset
    from model import CausalLM, ModelConfig
    ensure_gpu_available(args.gpu)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    config = load_config('configs/baseline.yaml')
    data = OrderedTokenDataset(config['data']['root'], 1024, config['data']['tokenizer_model'])
    model = CausalLM(ModelConfig(**config['model'])).cuda()
    optimizer = make_optimizer(model, config['training'], torch.device('cuda'))

    def update():
        optimizer.zero_grad(set_to_none=True)
        for index in range(0, 64, 8):
            with record_function('data_and_h2d'):
                x, y = data.batch(list(range(index, index + 8)))
                x, y = x.cuda(), y.cuda()
            with record_function('forward_loss'):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = model(x, y, loss_reduction='sum')
                    loss = result.loss / 65536
            with record_function('loss_finite_sync'):
                assert torch.isfinite(loss)
            with record_function('backward'):
                loss.backward()
            del result, loss, x, y
        with record_function('clip_optimizer'):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()

    for _ in range(2):
        update()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        update()
        torch.cuda.synchronize()
    report = profiler.key_averages().table(sort_by='self_cuda_time_total', row_limit=35)
    Path(args.output).write_text(report)
    print(report)


if __name__ == '__main__':
    main()
