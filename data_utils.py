"""
IQ信号数据加载和预处理模块
参考 train_improved_conv_tasnet.py 的数据加载机制
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os


class IQSignalDataset(Dataset):
    """IQ信号数据集"""
    
    def __init__(self, mix_path, source_paths, seq_len, num_sources, normalize=True):
        """
        Args:
            mix_path: 混合信号路径 (.dat)
            source_paths: 源信号路径列表
            seq_len: 序列长度
            num_sources: 源信号数量
            normalize: 是否进行归一化
        """
        self.normalize = normalize
        
        # 加载混合信号
        mix_data = np.fromfile(mix_path, dtype=np.float32)
        self.mix_data = mix_data.reshape(-1, 2, seq_len)
        
        # 加载源信号
        self.source_data_list = []
        for source_path in source_paths:
            source_data = np.fromfile(source_path, dtype=np.float32)
            source_data = source_data.reshape(-1, 2, seq_len)
            self.source_data_list.append(source_data)
        
        # 合并源信号
        self.source_data = np.stack(self.source_data_list, axis=1)
        
        self.seq_len = seq_len
        self.num_sources = num_sources
        
        # 计算归一化参数
        if self.normalize:
            self.mix_max = np.max(np.abs(self.mix_data))
            source_max = np.max(np.abs(self.source_data))
            self.max_val = max(self.mix_max, source_max)
    
    def __len__(self):
        return len(self.mix_data)
    
    def __getitem__(self, idx):
        # 获取混合信号
        mixed_signal = torch.from_numpy(self.mix_data[idx]).float()  # [2, L]
        
        # 获取源信号
        source_signals = torch.from_numpy(self.source_data[idx]).float()  # [num_sources, 2, L]
        
        # 归一化
        if self.normalize:
            mixed_signal = mixed_signal / (self.max_val + 1e-8)
            source_signals = source_signals / (self.max_val + 1e-8)
        
        return mixed_signal, source_signals


def get_train_val_loaders(mix_path, source_paths, batch_size=1, val_ratio=0.1, seq_len=128, num_sources=3, normalize=True):
    """
    获取训练和验证数据加载器
    
    Args:
        mix_path: 混合信号路径
        source_paths: 源信号路径列表
        batch_size: 批次大小
        val_ratio: 验证集比例
        seq_len: 序列长度
        num_sources: 源信号数量
        normalize: 是否进行归一化
    
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
    """
    # 创建数据集
    dataset = IQSignalDataset(mix_path, source_paths, seq_len, num_sources, normalize)
    
    # 划分训练和验证集
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # 创建数据加载器
    # num_workers设置为CPU核心数，提高数据加载效率
    import multiprocessing
    num_workers = min(multiprocessing.cpu_count(), 8)  # 最多使用8个worker
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # 启用内存锁页，加速GPU数据传输
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def load_single_dataset(data_dir, seq_len=128, normalize=True):
    """
    从目录加载完整的数据集
    
    Args:
        data_dir: 数据目录路径
        seq_len: 序列长度
        normalize: 是否进行归一化
    
    Returns:
        mix_data: 混合信号 [N, 2, L]
        source_data: 源信号 [N, num_sources, 2, L]
    """
    # 加载混合信号
    mix_path = os.path.join(data_dir, 'mix.dat')
    mix_data = np.fromfile(mix_path, dtype=np.float32)
    mix_data = mix_data.reshape(-1, 2, seq_len)
    
    # 加载源信号
    source_data_list = []
    for i in range(1, 4):
        source_path = os.path.join(data_dir, f'source{i}.dat')
        if os.path.exists(source_path):
            source_data = np.fromfile(source_path, dtype=np.float32)
            source_data = source_data.reshape(-1, 2, seq_len)
            source_data_list.append(source_data)
    
    # 合并源信号
    source_data = np.stack(source_data_list, axis=1)
    
    # 归一化
    if normalize:
        mix_max = np.max(np.abs(mix_data))
        source_max = np.max(np.abs(source_data))
        max_val = max(mix_max, source_max)
        mix_data = mix_data / (max_val + 1e-8)
        source_data = source_data / (max_val + 1e-8)
    
    return mix_data, source_data


def iq_data_augmentation(signal, snr_range=(0, 10), enable_augmentation=False, augmentation_config=None):
    """
    IQ信号数据增强
    
    Args:
        signal: [B, 2, L] 或 [B, num_sources, 2, L] 原始信号
        snr_range: SNR范围 (min, max)
        enable_augmentation: 是否启用数据增强
        augmentation_config: 数据增强配置字典
    
    Returns:
        augmented_signal: 增强后的信号
    """
    if not enable_augmentation:
        return signal
    
    if augmentation_config is None:
        augmentation_config = {
            'add_noise': False,
            'random_scale': False,
            'phase_rotation': False,
            'time_shift': False
        }
    
    augmented_signal = signal.clone()
    
    # 1. 添加噪声
    if augmentation_config.get('add_noise', False):
        noise = torch.randn_like(signal) * 0.01
        augmented_signal = augmented_signal + noise
    
    # 2. 随机缩放
    if augmentation_config.get('random_scale', False):
        scale = 0.8 + 0.4 * torch.rand(1)
        augmented_signal = augmented_signal * scale
    
    # 3. 随机相位旋转
    if augmentation_config.get('phase_rotation', False):
        signal_shape = signal.shape
        if len(signal_shape) == 3:
            signal_complex = signal[:, 0, :] + 1j * signal[:, 1, :]
            phase = torch.rand(1) * 2 * np.pi
            rotated = signal_complex * torch.exp(1j * phase)
            augmented_signal[:, 0, :] = rotated.real
            augmented_signal[:, 1, :] = rotated.imag
        elif len(signal_shape) == 4:
            for i in range(signal_shape[1]):
                signal_complex = signal[:, i, 0, :] + 1j * signal[:, i, 1, :]
                phase = torch.rand(1) * 2 * np.pi
                rotated = signal_complex * torch.exp(1j * phase)
                augmented_signal[:, i, 0, :] = rotated.real
                augmented_signal[:, i, 1, :] = rotated.imag
    
    # 4. 时间偏移
    if augmentation_config.get('time_shift', False):
        shift = torch.randint(-10, 10, (1,)).item()
        augmented_signal = torch.roll(augmented_signal, shifts=shift, dims=-1)
    
    return augmented_signal
