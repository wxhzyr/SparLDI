# 实现自编码器带掩码的方式
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


def get_z_curve_index(i, j):
    """
    计算 (i, j) 位置的 Z-curve 序号
    """
    index = 0
    bit = 1
    while i > 0 or j > 0:
        index |= ((i & 1) << bit) | ((j & 1) << (bit - 1))
        i >>= 1
        j >>= 1
        bit += 2
    return index
def get_hilbert_index(i, j, n):
    """
    处理非2幂次尺寸的希尔伯特编码，自动扩展矩阵到最近的2的幂次。
    - i, j: 原始坐标（需满足 0 ≤ i, j < n）
    - n: 原始矩阵尺寸（n×n，不要求是2的幂次）
    """
    # 1. 计算扩展到最近的2的幂次
    s = 1
    while s < n:
        s <<= 1  # 等价于 s *= 2
        
    # 2. 坐标边界检查
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"坐标({i}, {j})超出矩阵范围[0, {n-1}]")

    # 3. 希尔伯特编码核心算法（基于扩展后的尺寸s）
    def rotate(s_block, x, y, rx, ry):
        """根据当前块方向旋转/翻转坐标"""
        if ry == 0:
            if rx:
                x = s_block - 1 - x
                y = s_block - 1 - y
            x, y = y, x
        return x, y

    index = 0
    x, y = i, j  # 注意：这里直接使用原始坐标，因为s≥n会覆盖有效区域
    current_s = s // 2  # 初始层级块大小

    while current_s > 0:
        # 提取当前层级的位
        rx = (x & current_s) > 0
        ry = (y & current_s) > 0
            
        # 计算当前层级的索引贡献
        index += current_s * current_s * ((3 * rx) ^ ry)
            
        # 调整坐标方向以匹配希尔伯特曲线路径
        x, y = rotate(current_s, x, y, rx, ry)
            
        # 进入更细的层级
        current_s >>= 1  # 等价于 current_s = current_s // 2

    return index

# 第一种实现
class LargeAutoencoder(nn.Module):
    def __init__(self, input_rows, input_cols, hidden_dim=256):
        super(LargeAutoencoder, self).__init__()
        input_size = input_rows * input_cols
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.ReLU()
        )
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, input_size),
            nn.ReLU()
        )
        self.input_rows = input_rows
        self.input_cols = input_cols

    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        x = self.encoder(x)
        x = self.decoder(x)
        x = x.view(batch_size, self.input_rows, self.input_cols)
        return x
    

# 训练方法的实现

def train_autoencoder(model, criterion, optimizer, data_loaders, num_epochs=1000):
    for epoch in range(num_epochs):
        total_loss = 0
        for data_loader in data_loaders:
            for masked_inputs, targets in data_loader:
                optimizer.zero_grad()
                outputs = model(masked_inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
        if epoch % 100 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {total_loss / len(data_loaders):.4f}')


# 训练数据处理方法的实现，这个实现是有待商榷的

def prepare_data(knn_points_grid, mask_ratio=0.15):
    rows, cols = knn_points_grid.shape
    num_elements = rows * cols
    num_masked = int(num_elements * mask_ratio)
    masked_indices = np.random.choice(num_elements, num_masked, replace=False)
    masked_matrix = knn_points_grid.copy()
    masked_matrix.flat[masked_indices] = 0
    masked_tensor = torch.tensor(masked_matrix, dtype=torch.float32).unsqueeze(0)
    target_tensor = torch.tensor(knn_points_grid, dtype=torch.float32).unsqueeze(0)
    return masked_tensor, target_tensor

class IndexAutoencoder(nn.Module):
    def __init__(self, input_rows, input_cols, hidden_dim=256):
        super(IndexAutoencoder, self).__init__()
        input_size = input_rows * input_cols
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * input_rows * input_cols, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.ReLU()
        )
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, input_size),
            nn.ReLU()
        )
        self.input_rows = input_rows
        self.input_cols = input_cols

    def forward(self, x):
        batch_size = x.size(0)
        x = self.encoder(x)
        x = self.decoder(x)
        x = x.view(batch_size, self.input_rows, self.input_cols)
        return x
    
    def prepare_data(self, knn_points_grid, flag_grid, mask_ratio=0.15, device='cpu'):
        rows, cols = knn_points_grid.shape
        num_elements = rows * cols
        num_masked = int(num_elements * mask_ratio)
        masked_indices = np.random.choice(num_elements, num_masked, replace=False)
        masked_matrix = knn_points_grid.copy()
        masked_matrix.flat[masked_indices] = 0

        # 合并 masked_matrix 和 flag_grid
        combined_matrix = np.stack([masked_matrix, flag_grid], axis=0)

        combined_tensor = torch.tensor(combined_matrix, dtype=torch.float32).unsqueeze(0).to(device)
        target_tensor = torch.tensor(knn_points_grid, dtype=torch.float32).unsqueeze(0).to(device)
        return combined_tensor, target_tensor
    
    def predict_missing_values(self, knn_points_grid, indexWay='hilbert', device='cuda'):
            # 生成 flag_grid
            flag_grid = np.zeros_like(knn_points_grid)
            for i in range(knn_points_grid.shape[0]):
                for j in range(knn_points_grid.shape[1]):
                    if indexWay == 'hilbert':
                        flag_grid[i, j] = get_hilbert_index(i, j, knn_points_grid.shape[0])
                    elif indexWay == 'z_curve':
                        flag_grid[i, j] = get_z_curve_index(i, j)
            
            self.to(device)
            self.eval()
            combined_matrix = np.stack([knn_points_grid, flag_grid], axis=0)
            input_tensor = torch.tensor(combined_matrix, dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = self.forward(input_tensor)
            
            completed_grid = output.squeeze().cpu().numpy()
            return completed_grid

    def My_train(self, knn_points_grid, indexWay='hilbert', num_epochs=1000, mask_ratio=0.15, batch_size=1, device='cuda'):
        rows, cols = knn_points_grid.shape
        flag_grid = np.zeros_like(knn_points_grid)
        
        # 生成 flag_grid
        for i in range(rows):
            for j in range(cols):
                if indexWay == 'hilbert':
                    flag_grid[i, j] = get_hilbert_index(i, j, rows)
                elif indexWay == 'z_curve':
                    flag_grid[i, j] = get_z_curve_index(i, j)
        
        # 将模型迁移到指定设备
        self.to(device)
        
        # 一次性生成所有训练数据并迁移到 GPU
        masked_inputs_list = []
        targets_list = []
        for _ in range(rows * cols):  # 假设每个 epoch 的 batch 数量
            masked_inputs, targets = self.prepare_data(knn_points_grid, flag_grid, mask_ratio=mask_ratio, device=device)
            masked_inputs_list.append(masked_inputs)
            targets_list.append(targets)
        
        # 将所有数据堆叠成单个张量
        all_masked_inputs = torch.cat(masked_inputs_list, dim=0)
        all_targets = torch.cat(targets_list, dim=0)
        
        # 创建 DataLoader
        dataset = torch.utils.data.TensorDataset(all_masked_inputs, all_targets)
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # 定义损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=0.001, weight_decay=1e-5)
        
        # 开始训练
        print('Training started...')
        for epoch in range(num_epochs):
            total_loss = 0
            
            for masked_inputs_batch, targets_batch in data_loader:
                optimizer.zero_grad()
                outputs = self.forward(masked_inputs_batch)
                loss = criterion(outputs, targets_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            # 打印每个 epoch 的损失
            if epoch % 10 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {total_loss:.4f}')