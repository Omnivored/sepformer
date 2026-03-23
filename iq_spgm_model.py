"""
IQ信号SPGM模型适配层
将原始SPGM模型适配为处理IQ信号（双通道输入）
"""

import torch
import torch.nn as nn
import sys
import os

# 添加model目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from model.utils.dual_path import Encoder, Decoder, Dual_Path_Model, SBTransformerBlock
from model.SPGM_configs import spgm_base
from model.SPGM import SPGMBlock, Pooling


class IQSPGMWrapper(nn.Module):
    """IQ信号SPGM模型包装器
    
    将原始SPGM模型适配为处理IQ信号（I路和Q路双通道输入）
    """
    
    def __init__(self, config):
        """
        Args:
            config: 模型配置字典
        """
        super(IQSPGMWrapper, self).__init__()
        
        self.config_name = config.get("config_name", "iq-spgm-base")
        self.sample_rate = config.get("sample_rate", 8000)
        self.num_spks = config.get("masknet_numspks", 2)
        
        # Encoder: in_channels=2 (I和Q)
        self.encoder = Encoder(
            kernel_size=config['encoder_kernel_size'],
            out_channels=config['encoder_out_nchannels'],
            in_channels=2,  # 修改为2：双通道IQ信号
        )
        
        # Intra Model (Transformer)
        intra_model = SBTransformerBlock(
            num_layers=config['intra_numlayers'],
            d_model=config['encoder_out_nchannels'],
            nhead=config['intra_nhead'],
            d_ffn=config['intra_dffn'],
            dropout=config['intra_dropout'],
            use_positional_encoding=config['intra_use_positional'],
            norm_before=config['intra_norm_before'],
        )
        
        # SPGM Block
        spgm_block = SPGMBlock(
            n_embd=config['encoder_out_nchannels'],
            pool=config['spgm_block_pool'],
            att_h=config['spgm_block_att_h'],
            att_dropout=config['spgm_block_att_dropout'],
        )
        
        # MaskNet
        self.masknet = Dual_Path_Model(
            in_channels=config['encoder_out_nchannels'],
            out_channels=config['encoder_out_nchannels'],
            intra_model=intra_model,
            inter_model=spgm_block,
            num_layers=config['masknet_numlayers'],
            norm=config['masknet_norm'],
            K=config['masknet_chunksize'],
            num_spks=self.num_spks,
            skip_around_intra=config['masknet_extraskipconnection'],
            linear_layer_after_inter_intra=config['masknet_useextralinearlayer'],
        )
        
        # Decoder: in_channels=encoder_out_nchannels, out_channels=2 (IQ信号的I和Q通道)
        self.decoder = Decoder(
            in_channels=config['encoder_out_nchannels'],
            out_channels=2,  # 修改为2：IQ信号的I和Q通道
            kernel_size=config['encoder_kernel_size'],
            stride=config['encoder_kernel_size'] // 2,
            bias=False,
        )
        
        # 重新初始化网络参数
        for module in [self.encoder, self.masknet, self.decoder]:
            self.reset_layer_recursively(module)
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
    
    def reset_layer_recursively(self, layer):
        """递归重新初始化网络参数"""
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
        for child_layer in layer.modules():
            if layer != child_layer:
                self.reset_layer_recursively(child_layer)
    
    def forward(self, mix):
        """
        处理IQ信号混合
        
        Args:
            mix: [B, 2, L] - 混合IQ信号
        
        Returns:
            est_sources: [B, num_sources, 2, L] - 分离后的源信号
        """
        # Encoder编码
        # 输入: [B, 2, L]
        # 输出: [B, N, T]

        mix_w = self.encoder(mix)
        
        # MaskNet估计掩码
        # 输入: [B, N, T]
        # 输出: [num_sources, B, N, T]
        est_mask = self.masknet(mix_w)
        
        # 分离特征 - 与原始SPGM保持一致
        # mix_w: [B, N, T] → [num_sources, B, N, T]
        # est_mask: [num_sources, B, N, T]
        # sep_feature: [num_sources, B, N, T]
        mix_w_expanded = torch.stack([mix_w] * self.num_spks)
        sep_feature = est_mask * mix_w_expanded
        
        # Decoder解码 - 逐个解码
        # sep_feature[i]: [B, N, T] → est_source[i]: [B, 2, L]
        est_sources_list = []
        for i in range(self.num_spks):
            est_source_i = self.decoder(sep_feature[i])
            est_sources_list.append(est_source_i.unsqueeze(-1))
        
        # 合并输出: [B, 2, L, num_sources]
        est_source = torch.cat(est_sources_list, dim=-1)

        
        # 重塑输出: [B, 2, L, num_sources] → [B, num_sources, 2, L]
        est_source = est_source.permute(0, 3, 1, 2)
        
        return est_source

    
    def inference(self, mix_signal):
        """
        推理模式，处理单个混合信号
        
        Args:
            mix_signal: [2, L] 或 [1, 2, L] - 混合IQ信号
        
        Returns:
            est_sources: [num_sources, 2, L] - 分离后的源信号
        """
        self.eval()
        
        with torch.no_grad():
            # 确保输入维度正确
            if len(mix_signal.shape) == 2:
                mix_signal = mix_signal.unsqueeze(0)  # [2, L] → [1, 2, L]
            
            # 移动到设备
            mix_signal = mix_signal.to(self.device)
            
            # 模型预测
            est_sources = self.forward(mix_signal)  # [1, num_sources, 2, L]
            
            # 移除batch维度
            est_sources = est_sources.squeeze(0)  # [num_sources, 2, L]
            
            # 归一化每个源信号
            for i in range(est_sources.shape[0]):
                signal = est_sources[i]
                signal = signal / (signal.abs().max() + 1e-8)
                est_sources[i] = signal
        
        return est_sources.cpu()
    
    def save_checkpoint(self, epoch, optimizer, best_val_sdr, metrics, checkpoint_path):
        """
        保存检查点
        
        Args:
            epoch: 当前轮次
            optimizer: 优化器
            best_val_sdr: 最佳验证SDR
            metrics: 评估指标
            checkpoint_path: 检查点保存路径
        """
        state = {
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_sdr': best_val_sdr,
            'metrics': metrics,
            'config': {
                'config_name': self.config_name,
                'sample_rate': self.sample_rate,
                'num_spks': self.num_spks,
            }
        }
        torch.save(state, checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path):
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点路径
        
        Returns:
            start_epoch: 起始轮次
            best_val_sdr: 最佳验证SDR
            metrics: 评估指标
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.load_state_dict(checkpoint['model_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        best_val_sdr = checkpoint['best_val_sdr']
        metrics = checkpoint['metrics']
        
        return start_epoch, best_val_sdr, metrics
