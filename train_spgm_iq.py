"""
SPGM模型IQ信号训练脚本
基于 train_improved_conv_tasnet.py 的训练框架
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import logging
from datetime import datetime
import sys

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from iq_spgm_configs import iq_spgm_base, iq_spgm_opt, iq_spgm_3source, iq_spgm_4source
from data_utils import IQSignalDataset, get_train_val_loaders, iq_data_augmentation
from metrics import (
    calc_sdr, calc_complex_similarity, calc_si_snr, 
    calc_all_metrics, evaluate_model, get_evaluation_grade
)
from iq_spgm_model import IQSPGMWrapper


# ==================== 核心训练配置 ====================
TRAIN_CONFIG = {
    # 基础参数
    "seq_len": 128,          # 信号采样点数量
    "num_sources": 3,        # 待分离源信号数量
    "batch_size": 32,         # 批量大小
    "epochs": 100,           # 训练轮次
    "lr": 1e-4,              # 学习率
    
    # 数据路径
    "data_dir": r"E:\DATASETS\RML2016.10ABC\Mix\Way2\mix_3source_2k",
    
    # 模型保存
    "checkpoint_load_path": None,  # 断点恢复路径
    "checkpoint_path": "SPGM_IQ_3source.ckpt",  # 检查点保存路径
    "model_save_path": "best_spgm_iq_model.pth",  # 最优模型保存路径
    
    # 计算设备
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    
    # SPGM模型配置（从iq_spgm_configs.py导入）
    "spgm_config": "iq_spgm_3source",  # 使用3源信号配置
    
    # 训练优化
    "gradient_clipping": 5.0,
    "lr_scheduler": "ReduceLROnPlateau",
    "early_stopping_patience": 10,
    
    # 数据增强配置
    "enable_augmentation": False,
    "augmentation_config": {
        'add_noise': False,
        'random_scale': False,
        'phase_rotation': False,
        'time_shift': False
    },
}


def setup_logging(config):
    """设置日志记录"""
    # 创建日志目录
    log_dir = f"./logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(log_dir, exist_ok=True)
    
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/train.log"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # 记录训练信息
    logger.info("=" * 80)
    logger.info("开始训练")
    logger.info("=" * 80)
    logger.info(f"设备: {config['device']}")
    logger.info(f"数据路径: {config['data_dir']}")
    logger.info(f"源信号数量: {config['num_sources']}")
    logger.info(f"批量大小: {config['batch_size']}")
    logger.info(f"训练轮次: {config['epochs']}")
    logger.info(f"学习率: {config['lr']}")
    logger.info(f"序列长度: {config['seq_len']}")
    logger.info(f"数据增强: {config['enable_augmentation']}")
    logger.info(f"日志目录: {log_dir}")
    logger.info("=" * 80)
    
    return logger, log_dir


def get_spgm_config(config_name):
    """根据配置名称获取SPGM配置"""
    config_map = {
        "iq_spgm_base": iq_spgm_base,
        "iq_spgm_opt": iq_spgm_opt,
        "iq_spgm_3source": iq_spgm_3source,
        "iq_spgm_4source": iq_spgm_4source,
    }
    
    if config_name not in config_map:
        raise ValueError(f"未知的配置名称: {config_name}")
    
    # 修改配置以适配IQ信号
    config = config_map[config_name].copy()
    config['encoder_in_nchannels'] = 2  # 强制设置为双通道
    config['masknet_numspks'] = TRAIN_CONFIG['num_sources']  # 设置源信号数量
    
    return config


def create_model(config):
    """创建SPGM模型"""
    spgm_config = get_spgm_config(config['spgm_config'])
    model = IQSPGMWrapper(spgm_config)
    return model


def create_optimizer_and_scheduler(model, config):
    """创建优化器和学习率调度器"""
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    
    if config['lr_scheduler'] == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
    elif config['lr_scheduler'] == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=20, gamma=0.5
        )
    else:
        scheduler = None
    
    return optimizer, scheduler


def train_epoch(model, train_loader, optimizer, config, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch_idx, (mixed_signal, true_sources) in enumerate(train_loader):
        # 移动到设备
        mixed_signal = mixed_signal.to(config['device'])
        true_sources = true_sources.to(config['device'])
        
        # 数据增强
        if config['enable_augmentation']:
            mixed_signal = iq_data_augmentation(
                mixed_signal,
                enable_augmentation=True,
                augmentation_config=config['augmentation_config']
            )
        
        # 前向传播
        optimizer.zero_grad()
        pred_sources = model(mixed_signal)

        # 计算损失（使用负的SDR作为损失）
        sdr = calc_sdr(pred_sources, true_sources)
        loss = -sdr  # 最大化SDR等价于最小化负SDR
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if config['gradient_clipping'] > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config['gradient_clipping']
            )
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, SDR: {sdr:.4f}")
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate_epoch(model, val_loader, config):
    """验证一个epoch"""
    model.eval()
    
    with torch.no_grad():
        avg_metrics = evaluate_model(model, val_loader, config['device'])
    
    return avg_metrics


def save_checkpoint(model, epoch, optimizer, best_val_sdr, metrics, checkpoint_path):
    """保存检查点"""
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_sdr': best_val_sdr,
        'metrics': metrics,
    }
    torch.save(state, checkpoint_path)


def train():
    """主训练函数"""
    # 设置日志
    logger, log_dir = setup_logging(TRAIN_CONFIG)
    
    # 创建数据加载器
    logger.info("正在加载数据...")
    
    # 构建源信号路径
    source_paths = [
        os.path.join(TRAIN_CONFIG['data_dir'], f'source{i}.dat')
        for i in range(1, TRAIN_CONFIG['num_sources'] + 1)
    ]
    mix_path = os.path.join(TRAIN_CONFIG['data_dir'], 'mix.dat')
    
    train_loader, val_loader = get_train_val_loaders(
        mix_path=mix_path,
        source_paths=source_paths,
        batch_size=TRAIN_CONFIG['batch_size'],
        val_ratio=0.1,
        seq_len=TRAIN_CONFIG['seq_len'],
        num_sources=TRAIN_CONFIG['num_sources'],
        normalize=True
    )
    
    logger.info(f"训练集大小: {len(train_loader.dataset)}")
    logger.info(f"验证集大小: {len(val_loader.dataset)}")
    
    # 创建模型
    logger.info("正在创建模型...")
    model = create_model(TRAIN_CONFIG)
    logger.info(f"模型创建完成: {model.config_name}")
    
    # 加载检查点（如果指定）
    start_epoch = 0
    best_val_sdr = -float('inf')
    patience_counter = 0
    
    if TRAIN_CONFIG['checkpoint_load_path'] and os.path.exists(TRAIN_CONFIG['checkpoint_load_path']):
        logger.info(f"正在加载检查点: {TRAIN_CONFIG['checkpoint_load_path']}")
        checkpoint = torch.load(TRAIN_CONFIG['checkpoint_load_path'], map_location=TRAIN_CONFIG['device'])
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_sdr = checkpoint['best_val_sdr']
        logger.info(f"检查点加载完成，从第 {start_epoch} 轮继续训练")
    
    # 创建优化器和调度器
    optimizer, scheduler = create_optimizer_and_scheduler(model, TRAIN_CONFIG)
    
    if TRAIN_CONFIG['checkpoint_load_path'] and os.path.exists(TRAIN_CONFIG['checkpoint_load_path']):
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 训练循环
    logger.info("=" * 80)
    logger.info("开始训练")
    logger.info("=" * 80)
    
    for epoch in range(start_epoch, TRAIN_CONFIG['epochs']):
        logger.info(f"\n{'='*40}")
        logger.info(f"Epoch {epoch + 1}/{TRAIN_CONFIG['epochs']}")
        logger.info(f"{'='*40}")
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, TRAIN_CONFIG, epoch)
        logger.info(f"训练损失: {train_loss:.4f}")
        
        # 验证
        val_metrics = validate_epoch(model, val_loader, TRAIN_CONFIG)
        logger.info(f"验证指标:")
        logger.info(f"  SDR: {val_metrics['sdr']:.4f}")
        logger.info(f"  相似系数: {val_metrics['similarity']:.4f}")
        logger.info(f"  SI-SNR: {val_metrics['si_snr']:.4f}")
        
        # 学习率调度
        if scheduler is not None:
            if TRAIN_CONFIG['lr_scheduler'] == "ReduceLROnPlateau":
                scheduler.step(val_metrics['sdr'])
            else:
                scheduler.step()
        
        # 保存检查点
        checkpoint_path = os.path.join(log_dir, f"checkpoint_epoch_{epoch}.ckpt")
        save_checkpoint(model, epoch, optimizer, best_val_sdr, val_metrics, checkpoint_path)
        logger.info(f"检查点已保存: {checkpoint_path}")
        
        # 保存最佳模型
        if val_metrics['sdr'] > best_val_sdr:
            best_val_sdr = val_metrics['sdr']
            patience_counter = 0
            
            # 保存最佳模型
            best_model_path = os.path.join(log_dir, TRAIN_CONFIG['model_save_path'])
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"最佳模型已保存: {best_model_path}")
            logger.info(f"最佳SDR: {best_val_sdr:.4f}")
        else:
            patience_counter += 1
            logger.info(f"早停计数: {patience_counter}/{TRAIN_CONFIG['early_stopping_patience']}")
        
        # 早停检查
        if patience_counter >= TRAIN_CONFIG['early_stopping_patience']:
            logger.info(f"早停触发！最佳SDR: {best_val_sdr:.4f}")
            break
        
        # 评估等级
        grade = get_evaluation_grade(val_metrics['sdr'], val_metrics['similarity'])
        logger.info(f"评估等级: {grade}")
    
    logger.info("=" * 80)
    logger.info("训练完成")
    logger.info("=" * 80)
    logger.info(f"最佳验证SDR: {best_val_sdr:.4f}")
    logger.info(f"最佳模型保存路径: {os.path.join(log_dir, TRAIN_CONFIG['model_save_path'])}")
    
    return best_val_sdr


if __name__ == "__main__":
    train()
