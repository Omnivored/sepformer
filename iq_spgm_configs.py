"""
IQ信号SPGM模型配置文件
参考 model/SPGM_configs.py 的设计模式
"""

# ==================== 基础配置 ====================
iq_spgm_base = {
    'model_type': "spgm-iq",
    'sample_rate': 8000,
    'config_name': "iq-spgm-base",
    'encoder_kernel_size': 16,  # stride = kernel_size // 2 = 8
    'encoder_in_nchannels': 2,  # 修改：双通道IQ信号 (I和Q)
    'encoder_out_nchannels': 256,
    'masknet_chunksize': 250,
    'masknet_numlayers': 4,
    'masknet_norm': "ln",
    'masknet_useextralinearlayer': False,
    'masknet_extraskipconnection': True,
    'masknet_numspks': 2,  # 默认2个源信号
    'intra_numlayers': 8,
    'intra_nhead': 8,
    'intra_dffn': 1024,
    'intra_dropout': 0,
    'intra_use_positional': True,
    'intra_norm_before': True,
    'spgm_block_pool': 'att',
    'spgm_block_att_h': None,  # 仅在 pool='att' 时相关
    'spgm_block_att_dropout': 0,  # 仅在 pool='att' 时相关
}

# ==================== 优化配置 ====================
iq_spgm_opt = {
    'model_type': "spgm-iq",
    'sample_rate': 8000,
    'config_name': "iq-spgm-opt",
    'encoder_kernel_size': 16,
    'encoder_in_nchannels': 2,  # 修改：双通道IQ信号
    'encoder_out_nchannels': 256,
    'masknet_chunksize': 500,  # 修改：更大的chunk size
    'masknet_numlayers': 16,   # 修改：更多的masknet层
    'masknet_norm': "ln",
    'masknet_useextralinearlayer': False,
    'masknet_extraskipconnection': True,
    'masknet_numspks': 2,
    'intra_numlayers': 2,  # 修改：更少的intra层
    'intra_nhead': 8,
    'intra_dffn': 1024,
    'intra_dropout': 0,
    'intra_use_positional': True,
    'intra_norm_before': True,
    'spgm_block_pool': 'att',
    'spgm_block_att_h': None,
    'spgm_block_att_dropout': 0,
}

# ==================== 3源信号配置 ====================
iq_spgm_3source = {
    'model_type': "spgm-iq",
    'sample_rate': 8000,
    'config_name': "iq-spgm-3source",
    'encoder_kernel_size': 16,
    'encoder_in_nchannels': 2,
    'encoder_out_nchannels': 256,
    'masknet_chunksize': 250,
    'masknet_numlayers': 4,
    'masknet_norm': "ln",
    'masknet_useextralinearlayer': False,
    'masknet_extraskipconnection': True,
    'masknet_numspks': 3,  # 修改：3个源信号
    'intra_numlayers': 8,
    'intra_nhead': 8,
    'intra_dffn': 1024,
    'intra_dropout': 0,
    'intra_use_positional': True,
    'intra_norm_before': True,
    'spgm_block_pool': 'att',
    'spgm_block_att_h': None,
    'spgm_block_att_dropout': 0,
}

# ==================== 4源信号配置 ====================
iq_spgm_4source = {
    'model_type': "spgm-iq",
    'sample_rate': 8000,
    'config_name': "iq-spgm-4source",
    'encoder_kernel_size': 16,
    'encoder_in_nchannels': 2,
    'encoder_out_nchannels': 256,
    'masknet_chunksize': 250,
    'masknet_numlayers': 4,
    'masknet_norm': "ln",
    'masknet_useextralinearlayer': False,
    'masknet_extraskipconnection': True,
    'masknet_numspks': 4,  # 修改：4个源信号
    'intra_numlayers': 8,
    'intra_nhead': 8,
    'intra_dffn': 1024,
    'intra_dropout': 0,
    'intra_use_positional': True,
    'intra_norm_before': True,
    'spgm_block_pool': 'att',
    'spgm_block_att_h': None,
    'spgm_block_att_dropout': 0,
}
