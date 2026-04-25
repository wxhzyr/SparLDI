import torch
import torch.nn as nn
import torch.optim as optim
import h3
import math
import numpy as np
from typing import List, Tuple

class H3RelativePositionEncoder(nn.Module):
    def __init__(self, hidden_size: int, max_distance: float = 1000000.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_distance = max_distance
        
        # 编码器侧的相对位置编码
        self.encoder_pos_encoder = nn.Sequential(
            nn.Linear(3, hidden_size),  # 输入为距离、sin(方位角)、cos(方位角)
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        
    def h3_distance_and_azimuth(self, h3_index1: int, h3_index2: int) -> Tuple[float, float]:
        """计算两个H3网格之间的距离和方位角"""
        lat1, lng1 = h3.cell_to_latlng(h3_index1)
        lat2, lng2 = h3.cell_to_latlng(h3_index2)
        
        R = 6371000  # 地球半径(米)
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lng2 - lng1)
        
        a = math.sin(delta_phi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(delta_lambda/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        distance = R * c
        
        y = math.sin(delta_lambda) * math.cos(phi2)
        x = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(delta_lambda)
        azimuth = math.atan2(y, x)
        
        return distance, azimuth
    
    def encode_encoder_position(self, h3_indices: List[int]) -> torch.Tensor:
        """为编码器计算相对位置编码矩阵"""
        seq_len = len(h3_indices)
        pos_matrix = torch.zeros(seq_len, seq_len, self.hidden_size)
        
        for i in range(seq_len):
            for j in range(seq_len):
                if i != j:
                    distance, azimuth = self.h3_distance_and_azimuth(h3_indices[i], h3_indices[j])
                    rel_pos = torch.tensor([
                        distance/self.max_distance,
                        math.sin(azimuth),
                        math.cos(azimuth)
                    ])
                    pos_matrix[i, j] = self.encoder_pos_encoder(rel_pos)
        
        return pos_matrix

class PositionAwareAttention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                pos_bias: torch.Tensor = None):
        """带相对位置偏置的注意力计算"""
        q = self.query(query)
        k = self.key(key)
        v = self.value(value)
        
        # 标准注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_size)
        
        # 添加相对位置偏置
        if pos_bias is not None:
            pos_scores = torch.einsum('bnd,nm->bnm', q, pos_bias)
            attn_scores = attn_scores + pos_scores
        
        # 应用softmax获取注意力权重
        attn_weights = torch.softmax(attn_scores, dim=-1)
        
        # 加权求和
        output = torch.matmul(attn_weights, v)
        
        return output, attn_weights

class H3MissingAwareEmbedding(nn.Module):
    def __init__(self, h3_dim, hidden_size):
        super().__init__()
        self.h3_embedding = nn.Embedding(h3_dim, hidden_size)
        self.count_embedding = nn.Linear(1, hidden_size)
        self.mask_embedding = nn.Linear(1, hidden_size)
        
    def forward(self, h3_indices, counts, masks):
        """
        参数:
            h3_indices: H3索引 [batch_size, seq_len]
            counts: count值 [batch_size, seq_len, 1]
            masks: 缺失掩码 [batch_size, seq_len, 1] (1表示存在，0表示缺失)
        """
        # 嵌入H3索引
        h3_embedded = self.h3_embedding(h3_indices)
        
        # 嵌入count值
        count_embedded = self.count_embedding(counts)
        
        # 嵌入缺失掩码
        mask_embedded = self.mask_embedding(masks)
        
        # 组合所有嵌入
        combined = h3_embedded + count_embedded * masks + mask_embedded
        
        return combined

class H3SequenceCompletionModel(nn.Module):
    def __init__(self, h3_dim, hidden_size, num_layers, max_distance=1000000.0):
        super().__init__()
        self.embedding = H3MissingAwareEmbedding(h3_dim, hidden_size)
        self.relative_pos_encoder = H3RelativePositionEncoder(hidden_size, max_distance)
        self.attention_layers = nn.ModuleList([
            PositionAwareAttention(hidden_size) for _ in range(num_layers)
        ])
        self.feed_forward_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4),
                nn.ReLU(),
                nn.Linear(hidden_size * 4, hidden_size)
            ) for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(num_layers * 2)
        ])
        self.output_projection = nn.Linear(hidden_size, 1)  # 预测count值
        
    def forward(self, h3_indices, counts, masks):
        """
        参数:
            h3_indices: H3索引 [batch_size, seq_len]
            counts: count值 [batch_size, seq_len, 1]
            masks: 缺失掩码 [batch_size, seq_len, 1]
        """
        batch_size, seq_len = h3_indices.size()
        
        # 嵌入层
        x = self.embedding(h3_indices, counts, masks)
        
        # 计算相对位置编码矩阵
        rel_pos_matrix = torch.zeros(batch_size, seq_len, seq_len, x.size(-1), 
                                    device=h3_indices.device)
        for i in range(batch_size):
            pos_matrix = self.relative_pos_encoder.encode_encoder_position(
                h3_indices[i].tolist()
            )
            rel_pos_matrix[i] = pos_matrix
        
        # Transformer编码器层
        for i in range(len(self.attention_layers)):
            # 自注意力层
            residual = x
            x_norm = self.layer_norms[i*2](x)
            attn_output, _ = self.attention_layers[i](x_norm, x_norm, x_norm, rel_pos_matrix)
            x = residual + attn_output
            
            # 前馈网络层
            residual = x
            x_norm = self.layer_norms[i*2+1](x)
            ff_output = self.feed_forward_layers[i](x_norm)
            x = residual + ff_output
        
        # 输出层：预测完整序列
        output = self.output_projection(x)
        
        return output
    

def train_model_step_by_step(
    model: H3SequenceCompletionModel,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    num_epochs: int = 100,
    device: torch.device = torch.device('cuda'),
    missing_rates: List[float] = [0.1, 0.3, 0.5, 0.7]
):
    """
    逐步训练模型，从低缺失率到高缺失率
    
    参数:
        missing_rates: 训练过程中使用的缺失率列表，按顺序递增
    """
    best_val_loss = float('inf')
    
    for rate_idx, missing_rate in enumerate(missing_rates):
        print(f"\n===== Training with missing rate: {missing_rate} =====")
        
        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0
            
            for batch in train_loader:
                h3_indices = batch['h3_indices'].to(device)
                counts = batch['counts'].to(device)
                masks = batch['masks'].to(device)
                
                # 为训练创建人工缺失
                if missing_rate > 0:
                    # 随机选择一些位置进行掩盖
                    rand_mask = torch.rand_like(masks, dtype=torch.float32)
                    artificial_missing = (rand_mask < missing_rate).float()
                    
                    # 应用人工缺失
                    training_masks = masks * artificial_missing
                    
                    # 创建目标：只关注我们人工掩盖的位置
                    targets = counts.clone()
                    targets[masks == 0] = 0  # 只关注原始存在的值
                else:
                    training_masks = masks
                    targets = counts
                
                # 前向传播
                optimizer.zero_grad()
                predictions = model(h3_indices, counts, training_masks)
                
                # 计算损失：只考虑原始存在且被我们人工掩盖的位置
                loss = criterion(predictions[masks == 1], targets[masks == 1])
                
                # 反向传播和优化
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 验证
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    h3_indices = batch['h3_indices'].to(device)
                    counts = batch['counts'].to(device)
                    masks = batch['masks'].to(device)
                    
                    # 对于验证，使用实际缺失掩码
                    predictions = model(h3_indices, counts, masks)
                    
                    # 计算损失：只考虑原始存在的值
                    loss = criterion(predictions[masks == 1], counts[masks == 1])
                    val_loss += loss.item()
            
            # 计算平均损失
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            # 打印训练进度
            print(f'Epoch [{epoch+1}/{num_epochs}], '
                  f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), 'best_h3_completion_model.pth')
                print(f'Saved best model at epoch {epoch+1}')
        
        # 在每个缺失率训练后，加载最佳模型继续下一个阶段
        if rate_idx < len(missing_rates) - 1:
            model.load_state_dict(torch.load('best_h3_completion_model.pth'))
    
    print(f'Training complete. Best validation loss: {best_val_loss:.4f}')


class H3CompletionDataset(torch.utils.data.Dataset):
    def __init__(self, h3_indices_list, counts_list, missing_rate=0.0, seed=None):
        """
        创建H3网格补全数据集
        
        参数:
            h3_indices_list: H3索引列表的列表
            counts_list: count值列表的列表
            missing_rate: 生成的缺失率
            seed: 随机种子，用于可重复的缺失模式
        """
        self.h3_indices_list = h3_indices_list
        self.counts_list = counts_list
        self.missing_rate = missing_rate
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # 为每个样本生成缺失掩码
        self.masks_list = []
        for counts in counts_list:
            seq_len = len(counts)
            mask = torch.ones(seq_len, 1)
            
            # 随机选择一些位置设置为缺失
            if missing_rate > 0:
                missing_indices = torch.randperm(seq_len)[:int(seq_len * missing_rate)]
                mask[missing_indices] = 0
            
            self.masks_list.append(mask)
    
    def __len__(self):
        return len(self.h3_indices_list)
    
    def __getitem__(self, idx):
        return {
            'h3_indices': torch.tensor(self.h3_indices_list[idx], dtype=torch.long),
            'counts': torch.tensor(self.counts_list[idx], dtype=torch.float32).unsqueeze(-1),
            'masks': self.masks_list[idx]
        }

def evaluate_model(model, data_loader, device):
    """评估模型在完整序列补全任务上的性能"""
    model.eval()
    metrics = {
        'mse': 0.0,
        'mae': 0.0,
        'samples': 0
    }
    
    with torch.no_grad():
        for batch in data_loader:
            h3_indices = batch['h3_indices'].to(device)
            counts = batch['counts'].to(device)
            masks = batch['masks'].to(device)
            
            # 预测完整序列
            predictions = model(h3_indices, counts, masks)
            
            # 只计算缺失位置的误差
            missing_mask = (masks == 0)
            if torch.sum(missing_mask) > 0:
                # 均方误差
                mse = torch.mean((predictions[missing_mask] - counts[missing_mask])**2)
                metrics['mse'] += mse.item() * torch.sum(missing_mask).item()
                
                # 平均绝对误差
                mae = torch.mean(torch.abs(predictions[missing_mask] - counts[missing_mask]))
                metrics['mae'] += mae.item() * torch.sum(missing_mask).item()
                
                metrics['samples'] += torch.sum(missing_mask).item()
    
    if metrics['samples'] > 0:
        metrics['mse'] /= metrics['samples']
        metrics['mae'] /= metrics['samples']
    
    return metrics


# 示例：创建模型并训练
def main():
    # 设置参数
    h3_dim = 10000  # H3索引的可能取值数量
    hidden_size = 64
    num_layers = 2
    batch_size = 16
    num_epochs = 50
    
    # 生成示例数据
    def generate_example_data(num_samples, seq_len, h3_dim):
        h3_indices_list = []
        counts_list = []
        
        for _ in range(num_samples):
            # 随机生成H3索引
            h3_indices = np.random.randint(0, h3_dim, size=seq_len)
            
            # 生成对应的count值
            counts = np.random.randint(0, 100, size=seq_len)
            
            h3_indices_list.append(h3_indices)
            counts_list.append(counts)
        
        return h3_indices_list, counts_list
    
    # 生成训练和验证数据
    train_h3_indices, train_counts = generate_example_data(1000, 20, h3_dim)
    val_h3_indices, val_counts = generate_example_data(200, 20, h3_dim)
    
    # 创建数据集
    train_dataset = H3CompletionDataset(train_h3_indices, train_counts, missing_rate=0.0)
    val_dataset = H3CompletionDataset(val_h3_indices, val_counts, missing_rate=0.0)
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)
    
    # 初始化模型
    model = H3SequenceCompletionModel(h3_dim, hidden_size, num_layers)
    
    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 训练模型
    train_model_step_by_step(
        model, train_loader, val_loader, optimizer, criterion, 
        num_epochs=num_epochs, device=device,
        missing_rates=[0.1, 0.3, 0.5, 0.7]  # 逐步增加缺失率
    )
    
    # 评估模型
    metrics = evaluate_model(model, val_loader, device)
    print(f"Evaluation Metrics: MSE={metrics['mse']:.4f}, MAE={metrics['mae']:.4f}")

if __name__ == "__main__":
    main()