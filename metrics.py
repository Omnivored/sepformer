"""
IQ信号评估指标计算模块
包括：SDR、相似系数、SI-SNR等
"""

import torch
import numpy as np
from itertools import permutations


def calc_sdr(pred: torch.Tensor, true: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    计算信号失真比 (Signal-to-Distortion Ratio)
    
    Args:
        pred: [B, num_sources, 2, seq_len] 预测信号
        true: [B, num_sources, 2, seq_len] 真实信号
        eps: 防止除零
    
    Returns:
        sdr: 平均SDR值 (PyTorch张量)
    """
    # 将IQ信号转为复数形式（I为实部，Q为虚部）
    pred_complex = pred[..., 0, :] + 1j * pred[..., 1, :]  # [B, num_sources, seq_len]
    true_complex = true[..., 0, :] + 1j * true[..., 1, :]  # [B, num_sources, seq_len]
    
    # 计算能量
    true_energy = torch.abs(true_complex) ** 2  # [B, num_sources, seq_len]
    diff_energy = torch.abs(pred_complex - true_complex) ** 2  # [B, num_sources, seq_len]
    
    # 计算SDR
    sdr = 10 * torch.log10(
        torch.sum(true_energy, dim=-1) / (torch.sum(diff_energy, dim=-1) + eps) + eps
    )  # [B, num_sources]
    
    return torch.mean(sdr)


def calc_complex_similarity(pred: torch.Tensor, true: torch.Tensor, eps: float = 1e-8) -> float:
    """
    计算复数域相似系数（支持任意数量的源信号，解决顺序匹配问题）
    
    Args:
        pred: [B, num_sources, 2, seq_len] 预测信号
        true: [B, num_sources, 2, seq_len] 真实信号
        eps: 防止除零
    
    Returns:
        similarity: 最优匹配下的平均相似系数 (0~1)
    """
    B, num_sources, _, seq_len = pred.shape
    
    # 将IQ信号转为复数形式
    pred_complex = pred[..., 0, :] + 1j * pred[..., 1, :]  # [B, num_sources, seq_len]
    true_complex = true[..., 0, :] + 1j * true[..., 1, :]  # [B, num_sources, seq_len]
    
    # 归一化
    pred_norm = torch.sqrt(torch.sum(torch.abs(pred_complex) ** 2, dim=-1, keepdim=True) + eps)
    true_norm = torch.sqrt(torch.sum(torch.abs(true_complex) ** 2, dim=-1, keepdim=True) + eps)
    pred_normalized = pred_complex / (pred_norm + eps)
    true_normalized = true_complex / (true_norm + eps)
    
    # 计算所有排列的相似度
    best_similarity = -float('inf')
    
    for perm in permutations(range(num_sources)):
        similarity = 0
        for i, p in enumerate(perm):
            # 计算第i个预测与第p个真实的相似度
            sim = torch.abs(torch.sum(pred_normalized[:, i, :] * torch.conj(true_normalized[:, p, :]), dim=-1)) ** 2
            sim = sim / (seq_len + eps)
            similarity += sim
        
        similarity = torch.mean(similarity / num_sources)
        if similarity > best_similarity:
            best_similarity = similarity
    
    return best_similarity.item()


def calc_si_snr(pred: torch.Tensor, true: torch.Tensor, eps: float = 1e-8) -> float:
    """
    计算SI-SNR (Scale-Invariant Signal-to-Noise Ratio)
    
    Args:
        pred: [B, num_sources, 2, seq_len] 预测信号
        true: [B, num_sources, 2, seq_len] 真实信号
        eps: 防止除零
    
    Returns:
        si_snr: 平均SI-SNR值
    """
    # 将IQ信号转为复数形式
    pred_complex = pred[..., 0, :] + 1j * pred[..., 1, :]  # [B, num_sources, seq_len]
    true_complex = true[..., 0, :] + 1j * true[..., 1, :]  # [B, num_sources, seq_len]
    
    # 投影
    s_hat = torch.sum(pred_complex * torch.conj(true_complex), dim=-1, keepdim=True) / \
            (torch.sum(torch.abs(true_complex) ** 2, dim=-1, keepdim=True) + eps) * true_complex
    
    noise = pred_complex - s_hat
    
    si_snr = 10 * torch.log10(
        torch.sum(torch.abs(s_hat) ** 2, dim=-1) / (torch.sum(torch.abs(noise) ** 2, dim=-1) + eps) + eps
    )
    
    return torch.mean(si_snr).item()


def calc_all_metrics(pred: torch.Tensor, true: torch.Tensor) -> dict:
    """
    计算所有评估指标
    
    Args:
        pred: [B, num_sources, 2, seq_len] 预测信号
        true: [B, num_sources, 2, seq_len] 真实信号
    
    Returns:
        metrics: 包含SDR、相似系数、SI-SNR的字典
    """
    metrics = {
        'sdr': calc_sdr(pred, true),
        'similarity': calc_complex_similarity(pred, true),
        'si_snr': calc_si_snr(pred, true)
    }
    
    return metrics


def evaluate_model(model, val_loader, device):
    """
    评估模型性能
    
    Args:
        model: 模型
        val_loader: 验证数据加载器
        device: 计算设备
    
    Returns:
        avg_metrics: 平均评估指标
    """
    model.eval()
    total_metrics = {
        'sdr': [],
        'similarity': [],
        'si_snr': []
    }
    
    with torch.no_grad():
        for mixed_signal, true_sources in val_loader:
            mixed_signal = mixed_signal.to(device)
            true_sources = true_sources.to(device)
            
            # 模型预测
            pred_sources = model(mixed_signal)
            
            # 计算各项指标
            sdr = calc_sdr(pred_sources, true_sources)
            similarity = calc_complex_similarity(pred_sources, true_sources)
            si_snr = calc_si_snr(pred_sources, true_sources)
            
            # 将张量转换到CPU并转换为Python标量
            total_metrics['sdr'].append(sdr.cpu().item())
            total_metrics['similarity'].append(similarity)
            total_metrics['si_snr'].append(si_snr)
    
    # 计算平均值
    avg_metrics = {
        'sdr': np.mean(total_metrics['sdr']),
        'similarity': np.mean(total_metrics['similarity']),
        'si_snr': np.mean(total_metrics['si_snr'])
    }
    
    return avg_metrics


def get_evaluation_grade(avg_sdr, avg_similarity):
    """
    获取评估等级
    
    Args:
        avg_sdr: 平均SDR
        avg_similarity: 平均相似系数
    
    Returns:
        grade: 评估等级字符串
    """
    if avg_sdr > 15 and avg_similarity > 0.85:
        return "优秀 (Excellent)"
    elif avg_sdr > 10 and avg_similarity > 0.7:
        return "良好 (Good)"
    elif avg_sdr > 5 and avg_similarity > 0.5:
        return "一般 (Fair)"
    else:
        return "较差 (Poor)"
