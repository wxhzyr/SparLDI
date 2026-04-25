import torch
import torch.nn as nn
import numpy as np
import time
from scipy.spatial.distance import cdist


def to_device(tensor):
    return tensor.cuda() if torch.cuda.is_available() else tensor

class SpaFormerDataProcessor:
    """
    处理空间数据，为SpaFormer模型准备输入。
    遵循论文3.2节的数据处理流程
    """
    def __init__(self, node_coords: np.ndarray):
        """
        初始化处理器
        :param node_coords: 包含所有节点坐标的Numpy数组，形状为 (num_nodes, 2)，即 [lon, lat]
        """
        self.node_coords = torch.from_numpy(node_coords).float()
        self.num_nodes = node_coords.shape[0]

        # 计算并存储全局的相对位置信息
        self.relative_positions = self._calculate_relative_positions(self.node_coords)

        # 对相对位置信息进行全局标准化
        self.pos_mean = self.relative_positions.view(-1, 2).mean(dim=0)
        self.pos_std = self.relative_positions.view(-1, 2).std(dim=0)
        self.relative_positions_normalized = (self.relative_positions - self.pos_mean) / (self.pos_std + 1e-9)

    @staticmethod
    def _calculate_relative_positions(coords: torch.Tensor) -> torch.Tensor:
        """
        计算每对节点间的相对位置（距离和方位角）
        :param coords: 节点坐标张量，形状 (num_nodes, 2)
        :return: 相对位置张量，形状 (num_nodes, num_nodes, 2)
        """
        num_nodes = coords.shape[0]
        lon1, lat1 = coords[:, 0:1].unsqueeze(1), coords[:, 1:2].unsqueeze(1)
        lon2, lat2 = coords[:, 0:1].unsqueeze(0), coords[:, 1:2].unsqueeze(0)
        
        R = 6371
        d_lon = torch.deg2rad(lon2 - lon1)
        d_lat = torch.deg2rad(lat2 - lat1)
        lat1_rad = torch.deg2rad(lat1)
        lat2_rad = torch.deg2rad(lat2)
        
        a = torch.sin(d_lat / 2.0) ** 2 + torch.cos(lat1_rad) * torch.cos(lat2_rad) * torch.sin(d_lon / 2.0) ** 2
        c = 2 * torch.asin(torch.sqrt(a))
        distances = R * c

        y = torch.sin(d_lon) * torch.cos(lat2_rad)
        x = torch.cos(lat1_rad) * torch.sin(lat2_rad) - torch.sin(lat1_rad) * torch.cos(lat2_rad) * torch.cos(d_lon)
        azimuths = torch.rad2deg(torch.atan2(y, x))
        
        relative_positions = torch.stack([distances, azimuths], dim=-1)
        return relative_positions

    def process_sample_for_prediction(self, values):
        """
        为最终预测准备样本
        """
        values_tensor = None
        if not isinstance(values, torch.Tensor):
            values_tensor = torch.from_numpy(values).float()
        else:
            values_tensor = values.float()

        final_known_mask = ~torch.isnan(values_tensor)
        
        known_values = values_tensor[final_known_mask]
        val_mean = known_values.mean()
        val_std = known_values.std()

        filled_values = values_tensor.clone()
        filled_values[~final_known_mask] = val_mean # 使用均值填充原始nan
        
        normalized_values = (filled_values - val_mean) / (val_std + 1e-9)

        return normalized_values, final_known_mask, val_mean, val_std

class ShieldedMultiHeadAttentionWithSRPE(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, srpe, shield_mask):
        batch_size, seq_len, _ = x.shape
        q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        srpe = srpe.view(batch_size, seq_len, seq_len, self.num_heads, self.d_k).permute(0, 3, 1, 2, 4)

        q_exp = q.unsqueeze(3)
        k_exp = k.unsqueeze(2)
        
        attention_scores = torch.sum(q_exp * k_exp * srpe, dim=-1) / np.sqrt(self.d_k)

        if shield_mask is not None:
            attention_scores = attention_scores.masked_fill(shield_mask == 0, -1e9)

        attention_weights = torch.softmax(attention_scores, dim=-1)
        context = torch.matmul(attention_weights, v)
        
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_o(context)
        return output

class SpaFormerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = ShieldedMultiHeadAttentionWithSRPE(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, srpe, shield_mask):
        attn_output = self.self_attn(x, srpe, shield_mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class SpaFormer(nn.Module):
    def __init__(self, num_nodes, num_layers=3, d_model=16, num_heads=2, d_ff=256, dropout=0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_embedding = nn.Sequential(nn.Linear(1, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.srpe_embedding = nn.Sequential(nn.Linear(2, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.encoder_layers = nn.ModuleList([
            SpaFormerEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])

        
        self.prediction_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        
    def _create_shield_mask(self, known_mask):
        num_nodes = known_mask.shape[1]
        known_indices = known_mask.squeeze().nonzero(as_tuple=True)[0]
        
        # In this context, all nodes passed to the model are "known" from the model's perspective.
        # The shielding happens based on the provided mask.
        mask = torch.zeros(num_nodes, num_nodes, dtype=torch.bool, device=known_mask.device)
        
        # Create a grid of indices to efficiently perform comparisons
        q_indices = torch.arange(num_nodes, device=known_mask.device).view(-1, 1)
        k_indices = torch.arange(num_nodes, device=known_mask.device).view(1, -1)

        q_is_known = known_mask.squeeze()[q_indices.squeeze()]
        k_is_known = known_mask.squeeze()[k_indices.squeeze()]

        # A query can attend to a key if the key is known.
        mask = k_is_known.repeat(num_nodes, 1)
        # Or if the query is attending to itself (even if unknown)
        mask[q_indices == k_indices] = True
        
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, x, relative_positions, known_mask):
        # 确保所有输入张量和模型权重在同一设备上
        device = next(self.parameters()).device
        x = x.to(device)
        relative_positions = relative_positions.to(device)
        known_mask = known_mask.to(device)

        batch_size = x.shape[0]
        input_embed = self.input_embedding(x.unsqueeze(-1))
        
        srpe_output = self.srpe_embedding(relative_positions)
        srpe_embed = srpe_output.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)
        shield_mask = self._create_shield_mask(known_mask)
        h = input_embed
        for layer in self.encoder_layers:
            h = layer(h, srpe_embed, shield_mask)
        predictions = self.prediction_head(h).squeeze(-1)
        return predictions

def train_and_predict_on_single_sample(model, processor, data, num_iterations=2000, lr=0.001, mask_ratio=0.2):
    """
    对单个数据样本执行“在测试时训练”和预测。
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    # 准备数据
    coords = data[:, :2]
    values = data[:, 2]
    
    original_values = values.float()
    # 最终需要预测的未知位置
    final_unknown_mask = torch.isnan(original_values)
    
    # 用于训练的已知数据点
    known_values = original_values[~final_unknown_mask]
    known_indices = torch.where(~final_unknown_mask)[0]
    num_known = len(known_indices)

    print(f"开始在 {num_known} 个已知数据点上进行自监督训练...")
    start_time = time.time()
    
    for i in range(num_iterations):
        # --- 动态遮盖 ---
        # 1. 随机选择要遮盖的已知点 
        num_to_mask = max(1, int(num_known * mask_ratio))
        perm = torch.randperm(num_known)
        dynamic_mask_indices_in_known = perm[:num_to_mask] # 在已知点子集中的索引
        dynamic_mask_indices_global = known_indices[dynamic_mask_indices_in_known] # 在所有点中的全局索引

        # 2. 准备训练输入
        train_values = original_values.clone()
        # 将本次迭代中被遮盖的点也视为未知
        train_values[dynamic_mask_indices_global] = float('nan')
        
        # 3. 数据处理：均值填充和实例级标准化
        train_known_mask = ~torch.isnan(train_values)
        train_known_vals = train_values[train_known_mask]
        mean = train_known_vals.mean()
        std = train_known_vals.std()
        
        filled_vals = train_values.clone()
        filled_vals[torch.isnan(filled_vals)] = mean
        normalized_vals = (filled_vals - mean) / (std + 1e-9)
        
        # --- 模型训练 ---
        optimizer.zero_grad()
        
        # 前向传播
        predictions_norm = model(normalized_vals.unsqueeze(0), processor.relative_positions_normalized, train_known_mask.unsqueeze(0))
        
        # 只在本次被动态遮盖的点上计算损失
        target_norm = (original_values[dynamic_mask_indices_global] - mean) / (std + 1e-9)
        loss = loss_fn(predictions_norm[0, dynamic_mask_indices_global], target_norm)
        
        loss.backward()
        optimizer.step()
        
        if (i + 1) % 500 == 0:
            print(f"迭代 [{i+1}/{num_iterations}], 损失: {loss.item():.6f}")

    end_time = time.time()
    print(f"训练完成！耗时: {end_time - start_time:.2f} 秒")
    print("-" * 30)
    
    # --- 最终预测 ---
    print("使用训练好的模型进行最终预测...")
    model.eval()
    with torch.no_grad():
        # 使用所有已知的点来进行预测
        pred_input, pred_known_mask, pred_mean, pred_std = processor.process_sample_for_prediction(values)
        
        final_preds_norm = model(pred_input.unsqueeze(0), processor.relative_positions_normalized, pred_known_mask.unsqueeze(0))
        
        # 反标准化
        final_preds = final_preds_norm.squeeze(0) * pred_std + pred_mean
    
    # 组合最终结果
    completed_values = original_values.clone()
    completed_values[final_unknown_mask] = final_preds[final_unknown_mask]
    
    return completed_values

if __name__ == '__main__':
    # --- 1. 准备您的单一数据样本 ---
    sample_data = np.array([
        [114.17, 22.28, 5.5],    # 已知
        [114.19, 22.32, 7.2],    # 已知
        [114.10, 22.37, np.nan], # 缺失
        [114.23, 22.25, 4.1],    # 已知
        [114.15, 22.40, np.nan], # 缺失
        [114.25, 22.35, 8.9],    # 已知
        [114.05, 22.29, 3.4],    # 已知
        [114.12, 22.33, np.nan], # 缺失
        [114.20, 22.42, 10.1],   # 已知
        [114.08, 22.31, np.nan], # 缺失
    ])

    print("原始数据 (np.nan 表示缺失):")
    print(sample_data[:, 2])
    print("-" * 30)

    # --- 2. 初始化处理器和模型 ---
    processor = SpaFormerDataProcessor(node_coords=sample_data[:, :2])
    model = SpaFormer(
        num_nodes=sample_data.shape[0],
        num_layers=3,
        d_model=16,
        num_heads=2,
        d_ff=128
    ).cuda()

    # 将数据移动到 GPU
    sample_data = torch.tensor(sample_data).cuda()

    # --- 3. 执行训练和预测 ---
    # 您可以调整这些超参数
    final_results = train_and_predict_on_single_sample(
        model=model,
        processor=processor,
        data=sample_data,
        num_iterations=3000, # 增加迭代次数以更好地收敛
        lr=0.005,
        mask_ratio=0.25 # 在已知点中遮盖25%进行训练
    )
    
    print("-" * 30)
    print("预测完成后的数据:")

    final_results = np.array(final_results)
    print(np.round(final_results, 2))

    # 确保 sample_data 是 numpy 数组
    if not isinstance(sample_data, np.ndarray):
        raise TypeError("sample_data 必须是 numpy 数组，但实际类型为: {}".format(type(sample_data)))