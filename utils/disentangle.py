import pywt
import torch
import numpy as np

def disentangle(x, w, j):
    """Wavelet-based decomposition into low/high with robust padding and zero-mean high.

    Input x: [t, n] or [b, t, n] torch.Tensor
    Returns: [b, t, n, 3] where channels are [low, high, original]
    """
    # Preserve device/dtype
    device = x.device if torch.is_tensor(x) else torch.device('cpu')
    dtype = x.dtype if torch.is_tensor(x) else torch.float32

    # Ensure 3D [b, t, n]
    is_2d = (x.dim() == 2)
    if is_2d:
        x = x.unsqueeze(0)

    # To numpy, time last: [b, n, t]
    x_np = x.detach().cpu().permute(0, 2, 1).numpy()
    B, N, T = x_np.shape

    # Wavelet decompose along time with stable boundary handling
    # 使用更稳定的边界模式，减少边界偏置
    coef = pywt.wavedec(x_np, w, level=int(j), axis=-1, mode='periodization')

    # Reconstruct low (approximation only)
    coef_low = [coef[0]] + [None] * (len(coef) - 1)
    xl = pywt.waverec(coef_low, w, axis=-1, mode='periodization')

    # Align to original length via numpy padding/slicing
    def _align_len(arr, target_len):
        if arr.shape[-1] == target_len:
            return arr
        if arr.shape[-1] > target_len:
            return arr[..., :target_len]
        pad = target_len - arr.shape[-1]
        return np.pad(arr, ((0,0),(0,0),(0,pad)), mode='constant', constant_values=0.0)

    xl = _align_len(xl, T)

    # Define high as residual to preserve energy split and avoid suppression
    # xh = original - low, computed in numpy domain with aligned shapes
    xh = x_np - xl
    xh = _align_len(xh, T)
    # Remove DC bias from high (zero-mean per sample/node)
    xh = xh - xh.mean(axis=-1, keepdims=True)

    # Convert back to torch on original device/dtype
    xl_t = torch.from_numpy(np.ascontiguousarray(xl)).to(device=device, dtype=dtype)
    xh_t = torch.from_numpy(np.ascontiguousarray(xh)).to(device=device, dtype=dtype)
    x_t = torch.from_numpy(np.ascontiguousarray(x_np)).to(device=device, dtype=dtype)

    # Reconstruction diagnostics (on CPU for printing)
    with torch.no_grad():
        rec_err = (xl_t + xh_t - x_t).abs().mean().item()
        print(f"Reconstruction MAE (low+high vs original): {rec_err:.6f}")
        e_low = (xl_t ** 2).sum().item()
        e_high = (xh_t ** 2).sum().item()
        tot = e_low + e_high
        if tot > 0:
            print(f"Energy ratio - Low: {e_low/tot:.4f}, High: {e_high/tot:.4f}")
        # Centered (zero-mean) energy diagnostics to remove DC bias
        xl_c = xl_t - xl_t.mean(dim=-1, keepdim=True)
        x_c = x_t - x_t.mean(dim=-1, keepdim=True)
        e_low_c = (xl_c ** 2).sum().item()
        e_high_c = (xh_t ** 2).sum().item()
        tot_c = (x_c ** 2).sum().item()
        if tot_c > 0:
            print(f"Centered energy ratio - Low: {e_low_c/tot_c:.4f}, High: {e_high_c/tot_c:.4f}")

    # Back to [b, t, n, 3]
    x_combined = torch.stack([
        xl_t.permute(0, 2, 1),
        xh_t.permute(0, 2, 1),
        x_t.permute(0, 2, 1)
    ], dim=-1)

    if is_2d:
        x_combined = x_combined.squeeze(0)
    return x_combined