# =============================================================================
#  train.py — Training entry point for C-KFA experiments
#
#  HOW TO RUN:
#    python train.py --mode full_fused --dataset CIFAR10   --epochs 200
#    python train.py --mode full_fused --dataset CIFAR100  --epochs 200
#    python train.py --mode original   --dataset TINYIMAGENET --epochs 100
#    python train.py --mode full_fused --dataset TINYIMAGENET --epochs 100
# =============================================================================

import os, sys, time, json, random, datetime, argparse, multiprocessing
import numpy as np

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Local imports (all in src/)
sys.path.insert(0, os.path.dirname(__file__))
from models     import ResNet18Cifar
from dataloader import get_dataloaders
from optimizer  import AdaFisher, CUDA_AVAILABLE, CUDA_FUSED_AVAILABLE, FULL_FUSED_AVAILABLE

# ---------------------------------------------------------------------------
#  Hyperparameters
# ---------------------------------------------------------------------------
SEED            = 123
MAX_EPOCHS      = 200
BATCH_SIZE      = 256
TINY_BATCH_SIZE = 256
LR              = 0.001
WEIGHT_DECAY    = 5e-4
GAMMA           = 0.8
LAMBDA          = 1e-3
BETA            = 0.9
T_MAX           = 200
TCOV            = 100
NUM_WORKERS     = 4
CUTOUT_LEN      = 16
N_HOLES         = 1
OUTPUT_DIR      = 'results'

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'plots'), exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ---------------------------------------------------------------------------
#  GPU warmup
# ---------------------------------------------------------------------------
def gpu_warmup(model, loader, optimizer, criterion, device):
    model.train()
    X, y = next(iter(loader))
    X, y = X.to(device), y.to(device)
    optimizer.zero_grad()
    loss = criterion(model(X), y)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    optimizer.steps = 0
    for m in optimizer.modules:
        for d in [optimizer.H_D, optimizer.S_D,
                  optimizer.H_D_raw, optimizer.S_D_raw]:
            d.pop(m, None)


# ---------------------------------------------------------------------------
#  Train / eval
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_times, optim_times = [], []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss = criterion(model(X), y)
        loss.backward()

        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        optimizer.step()
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        total_times.append((t_end  - t0)   * 1000)
        optim_times.append((t_end  - t_opt) * 1000)

    return float(np.mean(total_times)), float(np.mean(optim_times))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        correct += (model(X).argmax(1) == y).sum().item()
        total   += y.size(0)
    return 100. * correct / total


# ---------------------------------------------------------------------------
#  Single experiment
# ---------------------------------------------------------------------------
MODE_LABELS = {
    'original':   'Original AdaFisher (kron, 5 ops) -- baseline',
    'cuda':       'Phase 2: fim_outer_add CUDA kernel',
    'cuda_fused': 'Phase 3: fused EMA + outer product kernel',
    'full_fused': 'Option 1: FULL fused step -- EMA+FIM+momentum+update in CUDA',
}

def run_experiment(fim_mode, dataset_name, device):
    print(f"\n  {'-'*66}")
    print(f"  {MODE_LABELS.get(fim_mode, fim_mode)}")
    print(f"  Dataset: {dataset_name}")
    bs_used = TINY_BATCH_SIZE if dataset_name == 'TINYIMAGENET' else BATCH_SIZE
    print(f"  Batch size: {bs_used}")
    print(f"  {'-'*66}")

    set_seed(SEED)
    train_loader, test_loader, num_classes = get_dataloaders(
        dataset_name,
        batch_size=BATCH_SIZE,
        tiny_batch_size=TINY_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        n_holes=N_HOLES,
        cutout_len=CUTOUT_LEN,
    )

    def make_model_and_opt():
        m = ResNet18Cifar(num_classes,
                          large_input=(dataset_name == 'TINYIMAGENET')).to(device)
        o = AdaFisher(m, lr=LR, beta=BETA, Lambda=LAMBDA,
                      gamma=GAMMA, TCov=TCOV,
                      weight_decay=WEIGHT_DECAY, dist=False,
                      fim_mode=fim_mode)
        s = CosineAnnealingLR(o, T_max=T_MAX)
        return m, o, s

    criterion = nn.CrossEntropyLoss()

    print("  Warming up GPU...")
    set_seed(SEED)
    model, optimizer, scheduler = make_model_and_opt()
    gpu_warmup(model, train_loader, optimizer, criterion, device)

    set_seed(SEED)
    model, optimizer, scheduler = make_model_and_opt()
    print("  GPU warm. Training...")

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    test_accs, step_ms, optim_ms = [], [], []
    best_acc = 0.
    t_start  = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        t_ep = time.time()
        avg_total, avg_opt = train_one_epoch(
            model, train_loader, optimizer, criterion, device)
        acc = evaluate(model, test_loader, device)
        scheduler.step()
        ep_w = time.time() - t_ep
        best_acc = max(best_acc, acc)
        test_accs.append(acc)
        step_ms.append(avg_total)
        optim_ms.append(avg_opt)

        if epoch == 1 or epoch % 10 == 0:
            elapsed = time.time() - t_start
            eta = str(datetime.timedelta(
                seconds=int(elapsed / epoch * (MAX_EPOCHS - epoch))))
            print(f"    Epoch {epoch:3d}/{MAX_EPOCHS} | Test:{acc:5.2f}% | "
                  f"Best:{best_acc:5.2f}% | "
                  f"Step:{avg_total:.2f}ms | Opt:{avg_opt:.2f}ms | "
                  f"EpochT:{ep_w:.1f}s | ETA:{eta}")

    total_h = (time.time() - t_start) / 3600.

    peak_mem_mb = 0.0
    if device.type == 'cuda':
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    arr_t = np.array(step_ms);  med_t = np.median(arr_t)
    arr_o = np.array(optim_ms); med_o = np.median(arr_o)
    avg_step_clean  = float(np.mean(arr_t[arr_t < med_t * 3.]))
    avg_optim_clean = float(np.mean(arr_o[arr_o < med_o * 3.]))

    print(f"\n  Done | Best:{best_acc:.2f}% | "
          f"Step(clean):{avg_step_clean:.2f}ms | "
          f"Opt(clean):{avg_optim_clean:.2f}ms | "
          f"Peak mem:{peak_mem_mb:.1f}MB | "
          f"Total:{total_h:.3f}h")

    return {
        'fim_mode':           fim_mode,
        'dataset':            dataset_name,
        'best_acc':           best_acc,
        'avg_step_ms_clean':  avg_step_clean,
        'avg_optim_ms_clean': avg_optim_clean,
        'peak_mem_mb':        peak_mem_mb,
        'total_hours':        total_h,
        'test_acc_curve':     test_accs,
        'step_ms_curve':      step_ms,
        'optim_ms_curve':     optim_ms,
    }


# ---------------------------------------------------------------------------
#  Summary table
# ---------------------------------------------------------------------------
def print_summary(results, dataset_name):
    ds       = [r for r in results if r and r['dataset'] == dataset_name]
    if not ds: return
    baseline = next((r for r in ds if r['fim_mode'] == 'original'), None)
    paper    = {'CIFAR10': '93.97%', 'CIFAR100': '77.17%',
                'TINYIMAGENET': 'N/A (not in paper)'}[dataset_name]

    print(f"\n{'='*110}")
    print(f"  RESULTS -- ResNet-18 on {dataset_name}  |  Paper target: {paper}")
    print(f"{'='*110}")
    print(f"  {'Mode':<14} {'Best Acc':>9} {'Step(ms)':>10} {'Opt(ms)':>9} "
          f"{'Mem(MB)':>9} {'Step Spd':>10} {'Opt Spd':>10} "
          f"{'Mem Saved':>11} {'Total':>8}")
    print(f"  {'-'*14} {'-'*9} {'-'*10} {'-'*9} {'-'*9} {'-'*10} {'-'*10} "
          f"{'-'*11} {'-'*8}")

    for r in ds:
        if baseline and r['fim_mode'] != 'original':
            step_spd  = (100 * (baseline['avg_step_ms_clean']  - r['avg_step_ms_clean'])
                         / baseline['avg_step_ms_clean'])
            opt_spd   = (100 * (baseline['avg_optim_ms_clean'] - r['avg_optim_ms_clean'])
                         / baseline['avg_optim_ms_clean'])
            base_mem  = baseline.get('peak_mem_mb', 0)
            this_mem  = r.get('peak_mem_mb', 0)
            mem_saved = (100 * (base_mem - this_mem) / base_mem) if base_mem > 0 else 0
            step_tag  = f"{step_spd:+.1f}%"
            opt_tag   = f"{opt_spd:+.1f}%"
            mem_tag   = f"{mem_saved:+.1f}%"
        else:
            step_tag = opt_tag = mem_tag = "BASELINE"

        print(f"  {r['fim_mode']:<14} {r['best_acc']:>8.2f}% "
              f"{r['avg_step_ms_clean']:>10.2f} "
              f"{r['avg_optim_ms_clean']:>9.2f} "
              f"{r.get('peak_mem_mb', 0):>9.1f} "
              f"{step_tag:>10} {opt_tag:>10} "
              f"{mem_tag:>11} "
              f"{r['total_hours']:>7.3f}h")

    print(f"{'='*110}")
    print(f"  NOTE: 'Opt(ms)'  = optimizer step only (thesis metric).")
    print(f"        'Step(ms)' = fwd + bwd + opt (total throughput).")
    print(f"        'Mem(MB)'  = peak GPU memory during training.\n")


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main():
    global MAX_EPOCHS, T_MAX

    parser = argparse.ArgumentParser(description='C-KFA Benchmark')
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                        choices=['CIFAR10', 'CIFAR100', 'TINYIMAGENET'])
    parser.add_argument('--mode', type=str, default='all',
                        choices=['original', 'cuda', 'cuda_fused',
                                 'full_fused', 'all'])
    parser.add_argument('--epochs', type=int, default=MAX_EPOCHS)
    args = parser.parse_args()

    MAX_EPOCHS = args.epochs
    T_MAX      = args.epochs

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*70}")
    print(f"  C-KFA — CUDA-accelerated AdaFisher (Kronecker–Outer Equivalence)")
    print(f"{'='*70}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU:  {props.name}")
        print(f"  VRAM: {props.total_memory/1e9:.1f} GB")
    print(f"  Mode: {args.mode} | Dataset: {args.dataset} | Epochs: {MAX_EPOCHS}")
    print(f"{'='*70}")

    if args.mode == 'all':
        modes = ['original']
        if CUDA_AVAILABLE:       modes.append('cuda')
        if CUDA_FUSED_AVAILABLE: modes.append('cuda_fused')
        if FULL_FUSED_AVAILABLE: modes.append('full_fused')
        else:
            print("  [NOTE] full_fused kernel not found -- run: python setup.py build_ext --inplace")
    else:
        modes = [args.mode]

    all_results = []
    for mode in modes:
        try:
            r = run_experiment(mode, args.dataset, device)
            all_results.append(r)
            out_path = os.path.join(OUTPUT_DIR, 'results.json')
            with open(out_path, 'w') as f:
                save = [{k: v for k, v in res.items()
                         if not k.endswith('_curve')}
                        for res in all_results if res]
                json.dump(save, f, indent=2)
        except Exception:
            import traceback
            traceback.print_exc()
            all_results.append(None)

    print_summary(all_results, args.dataset)
    print(f"  DONE. Results in: {OUTPUT_DIR}/\n")


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()