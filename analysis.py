# Analysis Script for Quantitative Evaluation of Best Model

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error  # Note: Linter may warn about unresolved import, ensure sklearn is installed
from types import SimpleNamespace
import torch.nn as nn
from utils.funcs import load_data, masked_loss
from model import DWTEnhancedSTGCN, SpeedPredictor, GCNModule, BranchAttentionFusion  # Use model classes
from Series_Mix import TemporalLSTM, TemporalCausalConv

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths for model and data
model_path = '/root/Trans/best_model.pth'  # Adjust path as needed
# data_path retained only if you need manual npz loading; not used by default
# data_path = '/root/Trans/data/PEMS04/PEMS04.npz'

# Load the best model
def _strip_prefix_from_state_dict(state_dict, prefixes=("module.",)):
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k
        for pref in prefixes:
            if new_key.startswith(pref):
                new_key = new_key[len(pref):]
        cleaned[new_key] = v
    return cleaned

def _extract_model_state_dict(ckpt: dict, stgcn_key: str = 'target_STGCN'):
    # Try common locations
    if isinstance(ckpt, dict):
        if stgcn_key in ckpt and isinstance(ckpt[stgcn_key], dict):
            sd = ckpt[stgcn_key]
            if 'state_dict' in sd and isinstance(sd['state_dict'], dict):
                return sd['state_dict']
            return sd
        if 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
            return ckpt['state_dict']
    return ckpt


def load_best_model(model_path, model_class, stgcn_key: str = 'target_STGCN', **model_args):
    if os.path.exists(model_path):
        model = model_class(**model_args).to(device)
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state_dict = _extract_model_state_dict(ckpt, stgcn_key=stgcn_key)
        state_dict = _strip_prefix_from_state_dict(state_dict, prefixes=("module.",))
        incompatible = model.load_state_dict(state_dict, strict=False)
        if hasattr(incompatible, 'missing_keys') and hasattr(incompatible, 'unexpected_keys'):
            print(f"Loaded with strict=False. Missing keys: {len(incompatible.missing_keys)}, Unexpected keys: {len(incompatible.unexpected_keys)}")
            if len(incompatible.unexpected_keys) > 0:
                print(f"Unexpected examples: {incompatible.unexpected_keys[:10]}")
        model.eval()
        print(f'Model loaded from {model_path}')
        return model
    else:
        raise FileNotFoundError(f'Model file not found at {model_path}')

# Feature Statistics and Range Analysis
def feature_statistics(features, branch_name):
    features_np = features.cpu().numpy()
    mean_val = np.mean(features_np)
    std_val = np.std(features_np)
    min_val = np.min(features_np)
    max_val = np.max(features_np)
    print(f'{branch_name} Branch Statistics:')
    print(f'  Mean: {mean_val:.4f}')
    print(f'  Std: {std_val:.4f}')
    print(f'  Min: {min_val:.4f}')
    print(f'  Max: {max_val:.4f}')
    return mean_val, std_val, min_val, max_val

# Updated Quantitative Analysis with Branch Analysis
def quantitative_analysis(model, test_dataloader, adj, causal_adj, speed_predictor=None, scaler=None):
    model.eval()
    predictions = []
    actuals = []
    high_freq_features = []
    low_freq_features = []
    fused_features = []
    batch_maes = []
    batch_rmses = []
    adj = adj.to(device)
    causal_adj = causal_adj.to(device)
    # Attention stats (read from model.attention_fusion.last_attn_stats)
    attn_records = []
    batch_idx = 0
    with torch.no_grad():
        for batch_X, batch_Y in test_dataloader.get_iterator():
            batch_X = torch.FloatTensor(batch_X).to(device)
            batch_Y = torch.FloatTensor(batch_Y).to(device)
            fused, high_freq, low_freq = model(batch_X, adj, causal_adj)
            if speed_predictor is not None:
                pred = speed_predictor(fused)
            else:
                pred = fused
            if scaler is not None:
                pred = scaler.inverse_transform(pred)
                batch_Y = scaler.inverse_transform(batch_Y)
            # Debug parity with main: first batch ranges
            if len(predictions) == 0:
                try:
                    print(f"[DEBUG] pred range: [{pred.min().item():.6f}, {pred.max().item():.6f}]")
                    print(f"[DEBUG] label range: [{batch_Y.min().item():.6f}, {batch_Y.max().item():.6f}]")
                except Exception:
                    pass
            predictions.append(pred.cpu().numpy())
            actuals.append(batch_Y.cpu().numpy())
            high_freq_features.append(high_freq.cpu())
            low_freq_features.append(low_freq.cpu())
            fused_features.append(fused.cpu())
            # Capture attention stats if available
            try:
                if hasattr(model, 'attention_fusion') and getattr(model.attention_fusion, 'last_attn_stats', None) is not None:
                    attn = model.attention_fusion.last_attn_stats
                    attn_records.append(attn)
                    try:
                        print(f"[ATTN batch {batch_idx}] diag_mean={attn[0]:.4f} off_mean={attn[1]:.4f} max_mean={attn[2]:.4f}")
                    except Exception:
                        pass
                # 保存首个样本的注意力热力图
                if batch_idx == 0 and getattr(model.attention_fusion, 'last_attn_sample', None) is not None:
                    try:
                        aw = model.attention_fusion.last_attn_sample.numpy()
                        plt.figure(figsize=(5, 4))
                        plt.imshow(aw, cmap='viridis', aspect='auto')
                        plt.colorbar()
                        plt.title('Attention Weights (sample 0)')
                        if not os.path.exists('/root/Trans/analysis_plots'):
                            os.makedirs('/root/Trans/analysis_plots')
                        plt.tight_layout()
                        plt.savefig('/root/Trans/analysis_plots/attention_heatmap_batch0.png')
                        plt.close()
                        print('Attention heatmap saved: /root/Trans/analysis_plots/attention_heatmap_batch0.png')
                    except Exception as _e:
                        print(f'Attention heatmap save failed: {_e}')
            except Exception:
                pass
            # Use the same masked_loss metric per batch as in main.py
            mae_b, rmse_b, _ = masked_loss(pred, batch_Y)
            batch_maes.append(mae_b.item())
            batch_rmses.append(rmse_b.item())
            batch_idx += 1
    predictions = np.concatenate(predictions, axis=0)
    actuals = np.concatenate(actuals, axis=0)
    high_freq_features = torch.cat(high_freq_features, dim=0)
    low_freq_features = torch.cat(low_freq_features, dim=0)
    fused_features = torch.cat(fused_features, dim=0)
    if len(attn_records) > 0:
        arr = np.array(attn_records)
        print(f"Attention weights - diag_mean: {arr[:,0].mean():.4f}, off_mean: {arr[:,1].mean():.4f}, max_mean: {arr[:,2].mean():.4f} over {len(attn_records)} batches")
    
    # Report metrics identical to main.py style (average of per-batch masked_loss)
    mae = float(np.mean(batch_maes)) if len(batch_maes) > 0 else float('nan')
    rmse = float(np.mean(batch_rmses)) if len(batch_rmses) > 0 else float('nan')
    print(f'MAE (masked_loss avg over batches): {mae:.4f}')
    print(f'RMSE (masked_loss avg over batches): {rmse:.4f}')
    
    # Feature statistics for each branch
    feature_statistics(high_freq_features, 'High Frequency')
    feature_statistics(low_freq_features, 'Low Frequency')
    feature_statistics(fused_features, 'Fused')
    
    return mae, rmse, predictions, actuals

# Visualization
def plot_predictions_vs_actuals(predictions, actuals, save_path='/root/Trans/analysis_plots', sample_indices=None, node_indices=None):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # Print shapes for clarity
    print(f"predictions shape: {predictions.shape}, actuals shape: {actuals.shape}")
    # Expect [B, pre_len, N]
    
    # Plot a few samples for a fixed node across horizon (12 steps)
    if sample_indices is None:
        sample_indices = list(range(min(3, predictions.shape[0])))
    if node_indices is None:
        node_indices = [0, 1, 2] if predictions.shape[-1] >= 3 else [0]
    for si in sample_indices:
        for ni in node_indices:
            try:
                y_true = actuals[si, :, ni]
                y_pred = predictions[si, :, ni]
                x_axis = np.arange(1, y_true.shape[0] + 1)
                plt.figure(figsize=(8, 4))
                plt.plot(x_axis, y_true, label='Actual', alpha=0.8)
                plt.plot(x_axis, y_pred, label='Predicted', alpha=0.8)
                plt.title(f'Sample {si} Node {ni} - 12-step Horizon')
                plt.xlabel('Horizon step')
                plt.ylabel('Value')
                plt.legend()
                fname = os.path.join(save_path, f'sample_{si}_node_{ni}_horizon.png')
                plt.savefig(fname)
                plt.close()
            except Exception as _e:
                print(f"Plot skip for sample {si} node {ni}: {_e}")
    print(f'Plots saved to {save_path}')

def compute_best_sample_index(predictions, actuals, reduction='mae'):
    """Return index of the sample with minimal error over horizon and nodes.
    predictions/actuals: [B, H, N]
    reduction: 'mae' or 'rmse'
    """
    diff = predictions - actuals
    if reduction == 'rmse':
        per_sample_error = np.sqrt(np.mean(np.square(diff), axis=(1, 2)))
    else:
        per_sample_error = np.mean(np.abs(diff), axis=(1, 2))
    best_idx = int(np.argmin(per_sample_error))
    best_err = float(per_sample_error[best_idx])
    print(f"Best sample index (by {reduction}): {best_idx}, error={best_err:.6f}")
    return best_idx, best_err

def compute_best_node_index(predictions, actuals, reduction='mae'):
    """Return index of the node with minimal error aggregated over samples and horizon.
    predictions/actuals: [B, H, N]
    reduction: 'mae' or 'rmse'
    """
    diff = predictions - actuals
    if reduction == 'rmse':
        per_node_error = np.sqrt(np.mean(np.square(diff), axis=(0, 1)))  # [N]
    else:
        per_node_error = np.mean(np.abs(diff), axis=(0, 1))  # [N]
    best_node = int(np.argmin(per_node_error))
    best_err = float(per_node_error[best_node])
    print(f"Best node index (by {reduction}): {best_node}, error={best_err:.6f}")
    return best_node, best_err

def compute_best_sample_for_node(predictions, actuals, node_idx: int, reduction='mae'):
    """For a fixed node, return the sample index with minimal error over horizon.
    predictions/actuals: [B, H, N]
    """
    diff = predictions[:, :, node_idx] - actuals[:, :, node_idx]  # [B, H]
    if reduction == 'rmse':
        per_sample_error = np.sqrt(np.mean(np.square(diff), axis=1))  # [B]
    else:
        per_sample_error = np.mean(np.abs(diff), axis=1)  # [B]
    best_idx = int(np.argmin(per_sample_error))
    best_err = float(per_sample_error[best_idx])
    print(f"Best sample for node {node_idx} (by {reduction}): {best_idx}, error={best_err:.6f}")
    return best_idx, best_err

def compute_worst_node_index(predictions, actuals, reduction='mae'):
    """Return index of the node with maximal error aggregated over samples and horizon.
    predictions/actuals: [B, H, N]
    reduction: 'mae' or 'rmse'
    """
    diff = predictions - actuals
    if reduction == 'rmse':
        per_node_error = np.sqrt(np.mean(np.square(diff), axis=(0, 1)))  # [N]
    else:
        per_node_error = np.mean(np.abs(diff), axis=(0, 1))  # [N]
    worst_node = int(np.argmax(per_node_error))
    worst_err = float(per_node_error[worst_node])
    print(f"Worst node index (by {reduction}): {worst_node}, error={worst_err:.6f}")
    return worst_node, worst_err

def plot_multi_nodes_overlay(predictions, actuals, sample_idx: int, node_indices, save_path='/root/Trans/analysis_plots', title_prefix=''):
    """Plot multiple nodes' predicted vs actual on the same axes for one sample.
    predictions/actuals: [B, H, N]
    node_indices: list[int]
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    H = predictions.shape[1]
    x_axis = np.arange(1, H + 1)
    plt.figure(figsize=(10, 4))
    # Plot per node
    for ni in node_indices:
        y_true = actuals[sample_idx, :, ni]
        y_pred = predictions[sample_idx, :, ni]
        plt.plot(x_axis, y_true, label=f'GT n{ni}', linewidth=2, alpha=0.9)
        plt.plot(x_axis, y_pred, '--', label=f'Pred n{ni}', linewidth=2, alpha=0.9)
    plt.xlabel('Horizon step')
    plt.ylabel('Value')
    if title_prefix:
        plt.title(f'{title_prefix} Sample {sample_idx} | nodes {node_indices}')
    else:
        plt.title(f'Sample {sample_idx} | nodes {node_indices}')
    plt.legend(ncol=2)
    plt.tight_layout()
    fname = os.path.join(save_path, f'multi_nodes_sample_{sample_idx}_nodes_{"-".join(map(str, node_indices))}.png')
    plt.savefig(fname)
    plt.close()
    print(f'Multi-nodes overlay plot saved: {fname}')

def plot_multi_nodes_time_series(predictions, actuals, node_indices, step: int = 0, start_sample: int = 0, length: int = 288, save_path='/root/Trans/analysis_plots', title_prefix=''):
    """Plot multi-node continuous time series by stitching consecutive samples at a fixed horizon step.
    - predictions/actuals: [S, H, N]
    - step: horizon index to stitch (e.g., 0 for 1-step ahead)
    - start_sample: starting sample index in stitched sequence
    - length: number of points to draw (e.g., 288 for 1 day at 5-min interval)
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    S = predictions.shape[0]
    start = max(0, min(start_sample, S - 1))
    end = min(S, start + length)
    if end <= start:
        print('plot_multi_nodes_time_series: invalid range, skip')
        return
    x_axis = np.arange(end - start)
    plt.figure(figsize=(12, 4))
    for ni in node_indices:
        y_true = actuals[start:end, step, ni]
        y_pred = predictions[start:end, step, ni]
        plt.plot(x_axis, y_true, label=f'GT n{ni}', linewidth=2, alpha=0.9)
        plt.plot(x_axis, y_pred, '--', label=f'Pred n{ni}', linewidth=2, alpha=0.9)
    plt.xlabel(f'Time (samples, step={step})')
    plt.ylabel('Value')
    if title_prefix:
        plt.title(f'{title_prefix} nodes {node_indices} | start {start} len {end-start}')
    else:
        plt.title(f'nodes {node_indices} | start {start} len {end-start}')
    plt.legend(ncol=2)
    plt.tight_layout()
    fname = os.path.join(save_path, f'multi_nodes_timeseries_nodes_{"-".join(map(str, node_indices))}_step{step}_start{start}_len{end-start}.png')
    plt.savefig(fname)
    plt.close()
    print(f'Multi-nodes time series plot saved: {fname}')

def plot_concatenated_node_segments(predictions, actuals, segments, save_path='/root/Trans/analysis_plots', title_prefix=''):
    """Concatenate segments from different nodes (possibly different positions) into one long series.
    segments: list of dicts, each with keys {"node": int, "start": int, "length": int, "step": int}
    Example: [{"node": 195, "start": 0, "length": 120, "step": 0}, {"node": 196, "start": 120, "length": 120, "step": 0}]
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    concat_true = []
    concat_pred = []
    boundaries = [0]
    labels = []
    S, H, N = predictions.shape
    for seg in segments:
        node = int(seg.get('node', 0))
        start = int(seg.get('start', 0))
        length = int(seg.get('length', 0))
        step = int(seg.get('step', 0))
        start = max(0, min(start, S - 1))
        end = max(start, min(S, start + length))
        if end <= start:
            continue
        y_true = actuals[start:end, step, node]
        y_pred = predictions[start:end, step, node]
        concat_true.append(y_true)
        concat_pred.append(y_pred)
        boundaries.append(boundaries[-1] + (end - start))
        labels.append(f'n{node}@[{start},{end})')
    if len(concat_true) == 0:
        print('plot_concatenated_node_segments: no valid segments, skip')
        return
    y_true_all = np.concatenate(concat_true, axis=0)
    y_pred_all = np.concatenate(concat_pred, axis=0)
    x_axis = np.arange(len(y_true_all))
    plt.figure(figsize=(12, 4))
    plt.plot(x_axis, y_true_all, label='GT', linewidth=2, alpha=0.9)
    plt.plot(x_axis, y_pred_all, '--', label='Pred', linewidth=2, alpha=0.9)
    for b in boundaries[1:-1]:
        plt.axvline(b, color='gray', linestyle=':', linewidth=1)
    plt.xlabel('Concatenated time (samples)')
    plt.ylabel('Value')
    title = f'{title_prefix} concat segments: ' + ' | '.join(labels)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    nodes_str = '-'.join([str(int(s['node'])) for s in segments])
    fname = os.path.join(save_path, f'concat_nodes_timeseries_nodes_{nodes_str}_len{len(y_true_all)}.png')
    plt.savefig(fname)
    plt.close()
    print(f'Concatenated segments plot saved: {fname}')

def plot_decomposition_samples(test_dataloader, scaler=None, sample_indices=None, node_indices=None, save_path='/root/Trans/analysis_plots'):
    """Plot original/low/high (from disentangle: [low, high, original]) for selected samples and nodes.
    Expects batch_X shaped [B, seq_len, N, 3].
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    # take first batch
    try:
        batch_X, _ = next(iter(test_dataloader.get_iterator()))
    except Exception:
        print('plot_decomposition_samples: cannot fetch batch')
        return
    X = np.array(batch_X)  # [B, T, N, 3] in standardized space
    B, T, N, C = X.shape
    if C < 3:
        print('plot_decomposition_samples: channel<3, skip')
        return
    if sample_indices is None:
        sample_indices = list(range(min(3, B)))
    if node_indices is None:
        node_indices = [0, 1, 2] if N >= 3 else [0]
    for si in sample_indices:
        for ni in node_indices:
            low = X[si, :, ni, 0]
            high = X[si, :, ni, 1]
            orig = X[si, :, ni, 2]
            # Inverse-standardize to physical units if scaler provided
            if scaler is not None and hasattr(scaler, 'mean') and hasattr(scaler, 'std'):
                mean = float(scaler.mean)
                std = float(scaler.std) if float(scaler.std) != 0 else 1.0
                low_plot = mean + std * low
                high_plot = std * high
                orig_plot = mean + std * orig
            else:
                low_plot, high_plot, orig_plot = low, high, orig
            x_axis = np.arange(1, T + 1)
            plt.figure(figsize=(10, 3))
            plt.plot(x_axis, orig_plot, label='Original', linewidth=2)
            plt.plot(x_axis, low_plot, label='Low', linewidth=2)
            plt.plot(x_axis, high_plot, label='High', linewidth=2)
            plt.title(f'Decomposition sample {si} node {ni}')
            plt.xlabel('History step')
            plt.ylabel('Value')
            plt.legend(ncol=3)
            plt.tight_layout()
            fname = os.path.join(save_path, f'decomp_sample_{si}_node_{ni}.png')
            plt.savefig(fname)
            plt.close()
            print(f'Decomposition plot saved: {fname}')

# New: per-horizon metrics (optional)
def compute_per_horizon_metrics(predictions, actuals):
    # predictions/actuals: [B, H, N]
    H = predictions.shape[1]
    maes = []
    rmses = []
    for h in range(H):
        y_true = actuals[:, h, :].reshape(actuals.shape[0], -1)
        y_pred = predictions[:, h, :].reshape(predictions.shape[0], -1)
        try:
            maes.append(mean_absolute_error(y_true, y_pred))
            rmses.append(np.sqrt(mean_squared_error(y_true, y_pred)))
        except Exception:
            diff = y_pred - y_true
            maes.append(float(np.mean(np.abs(diff))))
            rmses.append(float(np.sqrt(np.mean(diff ** 2))))
    return np.array(maes), np.array(rmses)

# Main execution
if __name__ == '__main__':
    # Model arguments - aligned with default values from main.py arg_parse
    model_args = {
        'input_dim': 1,  # Matches default in main.py
        'output_dim': 64,  # Matches default in main.py
        'temporal_dim': 64,  # Matches default in main.py
        'gcn_hidden': 64,  # Matches default in main.py
        'lstm_hidden': 64  # Matches default in main.py
    }
    
    # Build args for utils.funcs.load_data (avoid importing main.py)
    args = SimpleNamespace(
        dataset='4', seed=0, division_seed=0, model='DASTNet', labelrate=100, patience=20,
        input_dim=1, lstm_hidden=64, gcn_hidden=64, temporal_dim=64, output_dim=64,
        theta=1.0, p=1.0, q=1.0, learning_rate=1e-4, epoch=1, device=0,
        batch_size=64, seq_len=12, pre_len=12, split_ratio=0.7, normalize=True
    )

    # Load dataloaders and graphs for the chosen dataset
    _, _, test_dataloader, causal_adj, adj, scaler = load_data(args)

    # Load model
    model = load_best_model(model_path, DWTEnhancedSTGCN, stgcn_key='target_STGCN', **model_args)

    # Attach required submodules like in training (main.py)
    model.low_freq_temporal = TemporalLSTM(
        input_dim=1,
        lstm_hidden=model_args['lstm_hidden'],
        output_dim=model_args['temporal_dim']
    ).to(device)

    model.high_freq_temporal = TemporalCausalConv(
        input_dim=1,
        hidden_dim=model_args['lstm_hidden'],
        output_dim=model_args['temporal_dim'],
        kernel_size=3
    ).to(device)

    model.high_freq_spatial = GCNModule(
        input_dim=model_args['temporal_dim'],
        gcn_hidden=model_args['gcn_hidden'],
        output_dim=model_args['output_dim'],
        use_causal=False
    ).to(device)

    model.low_freq_spatial = GCNModule(
        input_dim=model_args['temporal_dim'],
        gcn_hidden=model_args['gcn_hidden'],
        output_dim=model_args['output_dim'],
        use_causal=True
    ).to(device)

    model.attention_fusion = BranchAttentionFusion(output_dim=model_args['output_dim']).to(device)

    # Reload weights now that submodules exist (tolerate mismatch)
    try:
        ckpt2 = torch.load(model_path, map_location=device, weights_only=False)
        sd2 = _strip_prefix_from_state_dict(_extract_model_state_dict(ckpt2, stgcn_key='target_STGCN'), prefixes=("module.",))
        model.load_state_dict(sd2, strict=False)
        # 如果checkpoint中包含共享融合层参数则尝试加载
        if isinstance(ckpt2, dict):
            if 'shared_attention_fusion' in ckpt2:
                try:
                    model.attention_fusion.load_state_dict(ckpt2['shared_attention_fusion'], strict=False)
                    print('Loaded shared_attention_fusion weights into analysis model.')
                except Exception as _ee:
                    print(f'shared_attention_fusion load skipped: {_ee}')
    except Exception as _e:
        print(f"Re-load after attaching submodules skipped: {_e}")

    model.eval()
    # 打印融合层线性层的权重范数，帮助判断是否已训练
    try:
        wq_n = float(model.attention_fusion.W_q.weight.norm().detach().cpu())
        wk_n = float(model.attention_fusion.W_k.weight.norm().detach().cpu())
        wv_n = float(model.attention_fusion.W_v.weight.norm().detach().cpu())
        print(f"[ATTN Weights Norm] W_q={wq_n:.4f} W_k={wk_n:.4f} W_v={wv_n:.4f}")
    except Exception:
        pass

    # Build and load SpeedPredictor from checkpoint if present
    adapted_mlp = nn.Sequential(
        nn.Linear(model_args['output_dim'], 32),
        nn.ReLU(),
        nn.Linear(32, args.pre_len),
    )
    speed_predictor = SpeedPredictor(adapted_mlp).to(device)
    try:
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict):
            if 'speed_predictor2' in ckpt:
                speed_predictor.load_state_dict(ckpt['speed_predictor2'], strict=False)
            elif 'speed_predictor1' in ckpt:
                speed_predictor.load_state_dict(ckpt['speed_predictor1'], strict=False)
    except Exception as _e:
        print(f"SpeedPredictor weights not loaded: {_e}")
        speed_predictor = None
    
    # Perform quantitative analysis
    mae, rmse, predictions, actuals = quantitative_analysis(model, test_dataloader, adj, causal_adj, speed_predictor, scaler)
    
    # Optional: per-horizon metrics
    try:
        ph_mae, ph_rmse = compute_per_horizon_metrics(predictions, actuals)
        print(f'Per-horizon MAE:  {np.round(ph_mae, 3)}')
        print(f'Per-horizon RMSE: {np.round(ph_rmse, 3)}')
    except Exception as _e:
        print(f'Per-horizon metrics failed: {_e}')
    
    # Visualize results (per-node horizon plots)
    plot_predictions_vs_actuals(predictions, actuals)

    # New: plot the best sample (lowest MAE over horizon and nodes)
    try:
        best_idx, best_err = compute_best_sample_index(predictions, actuals, reduction='mae')
        # Plot best sample across first few nodes
        plot_predictions_vs_actuals(predictions, actuals, sample_indices=[best_idx])
    except Exception as _e:
        print(f'Plot best sample failed: {_e}')

    # New: plot the best node with its best sample
    try:
        best_node, node_err = compute_best_node_index(predictions, actuals, reduction='mae')
        best_sample_for_node, se = compute_best_sample_for_node(predictions, actuals, best_node, reduction='mae')
        plot_predictions_vs_actuals(predictions, actuals, sample_indices=[best_sample_for_node], node_indices=[best_node])
        # Also draw an overlay of several nodes around the best node (e.g., best_node and its two neighbors if valid)
        neighbor_nodes = [best_node]
        if best_node - 1 >= 0:
            neighbor_nodes.insert(0, best_node - 1)
        if best_node + 1 < predictions.shape[-1]:
            neighbor_nodes.append(best_node + 1)
        plot_multi_nodes_overlay(predictions, actuals, best_sample_for_node, neighbor_nodes, title_prefix='Best node overlay')
        # 1) Best node: one-day segment (step=0)
        plot_multi_nodes_time_series(
            predictions,
            actuals,
            node_indices=[best_node],
            step=0,
            start_sample=0,
            length=min(288, predictions.shape[0]),
            title_prefix='Best node one-day'
        )
        # 2) Worst node: one-day segment (step=0)
        worst_node, _ = compute_worst_node_index(predictions, actuals, reduction='mae')
        plot_multi_nodes_time_series(
            predictions,
            actuals,
            node_indices=[worst_node],
            step=0,
            start_sample=0,
            length=min(288, predictions.shape[0]),
            title_prefix='Worst node one-day'
        )
        # 3) Multiple nodes (best±1): one-day overlay
        multi_nodes = [best_node]
        if best_node - 1 >= 0:
            multi_nodes.insert(0, best_node - 1)
        if best_node + 1 < predictions.shape[-1]:
            multi_nodes.append(best_node + 1)
        plot_multi_nodes_time_series(
            predictions,
            actuals,
            node_indices=multi_nodes,
            step=0,
            start_sample=0,
            length=min(288, predictions.shape[0]),
            title_prefix='Multiple nodes one-day'
        )
        # Concatenate segments from different nodes into one long curve (example: best_node-1, best_node, best_node+1 each 120 points)
        seg_len = min(120, predictions.shape[0])
        segments = []
        start_ptr = 0
        for ni in neighbor_nodes:
            segments.append({"node": int(ni), "start": int(start_ptr), "length": int(seg_len), "step": 0})
            start_ptr += seg_len
        plot_concatenated_node_segments(predictions, actuals, segments, title_prefix='Concat nodes')
    except Exception as _e:
        print(f'Plot best node/sample failed: {_e}')

    # New: plot decomposition of a few history windows for inspection
    try:
        plot_decomposition_samples(test_dataloader, scaler)
    except Exception as _e:
        print(f'Plot decomposition failed: {_e}')
    print('Analysis completed.')
