import time

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal

class GaussianMixtureModel(nn.Module):
    def __init__(self, num_components):
        super().__init__()
        self.num_components = num_components
        mux = torch.tensor([115.75, 117.25])
        muy = torch.tensor([39.25, 41.25])
        
        mu_x = torch.rand(num_components, 1) * (mux[1] - mux[0]) + mux[0]
        mu_y = torch.rand(num_components, 1) * (muy[1] - muy[0]) + muy[0]

        self.mu = nn.Parameter(torch.cat([mu_x, mu_y], dim=1))
        # self.mu = nn.Parameter(torch.randn(num_components, 2) * 2)  # 随机初始化均值 
        self.log_sigma = nn.Parameter(torch.zeros(num_components, 2))  # 对数标准差
        self.alpha_logits = nn.Parameter(torch.zeros(num_components))  # 混合权重对数

    def forward(self, x, y):
        # 生成网格点
        x_grid, y_grid = torch.meshgrid(x, y, indexing='xy')
        points = torch.stack([x_grid, y_grid], dim=-1)
        
        # 评估密度
        density = self._evaluate_density(points.reshape(-1, 2))
        return density.reshape(x.size(0), y.size(0))

    def _evaluate_density(self, points):
        """评估任意点的密度值（正确参数版本）"""
        sigma_sq = torch.exp(self.log_sigma)**2
        cov = torch.diag_embed(sigma_sq)
        mvn = MultivariateNormal(self.mu, cov)
        log_probs = mvn.log_prob(points.unsqueeze(1))  # (N, K)
        probs = torch.exp(log_probs.clamp(min=-20, max=20))
        alpha = torch.softmax(self.alpha_logits, dim=0)
        return (probs * alpha).sum(dim=1)

    # def integrateCircle(self, x0, y0, radius, r_samples=100, theta_samples=100):
    #     """
    #     支持批量处理的极坐标积分实现
    #     输入形状：
    #     x0: (B,) 中心x坐标的批次
    #     y0: (B,) 中心y坐标的批次
    #     radius: (B,) 半径的批次
    #     输出形状：(B,) 每个样本的积分结果
    #     """
    #     device = self.mu.device
    #     B = x0.shape[0]  # 批次大小
        
    #     # 生成标准化极坐标基 (避免重复生成)
    #     r_base = torch.linspace(0, 1, r_samples, device=device)  # (r_samples,)
    #     theta = torch.linspace(0, 2*np.pi, theta_samples, device=device)  # (theta_samples,)
        
    #     # 生成批量极坐标网格（使用广播机制）
    #     R = r_base.unsqueeze(0) * radius.unsqueeze(1)  # (B, r_samples)
    #     R = R.unsqueeze(-1)  # (B, r_samples, 1)
    #     Theta = theta.unsqueeze(0).unsqueeze(0)  # (1, 1, theta_samples)
        
    #     # 转换为笛卡尔坐标（使用广播）
    #     X = x0.view(B, 1, 1) + R * torch.cos(Theta)  # (B, r_samples, theta_samples)
    #     Y = y0.view(B, 1, 1) + R * torch.sin(Theta)  # (B, r_samples, theta_samples)
        
    #     # 计算面积元素（考虑批量差异）
    #     dr = radius / (r_samples - 1)  # (B,)
    #     dtheta = 2 * np.pi / (theta_samples - 1)
    #     area_elements = R * dr.view(B, 1, 1) * dtheta  # (B, r_samples, theta_samples)
        
    #     # 生成采样点（优化内存布局）
    #     points = torch.stack([X.reshape(B, -1), Y.reshape(B, -1)], dim=2)  # (B, N, 2)
        
    #     # 批量评估密度（合并所有点进行评估）
    #     density = self._evaluate_density(points.reshape(-1, 2))  # (B*N,)
    #     density = density.view(B, r_samples, theta_samples)  # (B, r_samples, theta_samples)
        
    #     # 执行批量积分
    #     integrals = (density * area_elements).sum(dim=(1,2))  # (B,)
    #     return integrals

    def integrateCircle(self, x0, y0, radius, r_samples=100, theta_samples=100):
        """
        极坐标系下的积分实现
        r_samples: 半径方向采样点数
        theta_samples: 角度方向采样点数
        """
        device = self.mu.device
        
        # 生成极坐标网格
        r = torch.linspace(0, radius, r_samples, device=device)
        theta = torch.linspace(0, 2*np.pi, theta_samples, device=device)
        
        # 创建极坐标网格
        R, Theta = torch.meshgrid(r, theta, indexing='ij')
        
        # 转换为笛卡尔坐标
        X = x0 + R * torch.cos(Theta)
        Y = y0 + R * torch.sin(Theta)
        
        # 计算面积元素 (r dr dθ)
        dr = radius / (r_samples - 1)
        dtheta = 2 * np.pi / (theta_samples - 1)
        area_elements = R * dr * dtheta  # 注意包含极坐标系的r项
        
        # 合并X和Y为二维张量
        points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
        density = self._evaluate_density(points)
        density = density.reshape(R.shape)  # 调整形状以匹配网格
        
        # 积分计算
        integral = (density * area_elements).sum()
        return integral

    def integrateRectangle(self, x1, y1, x2, y2):
        # 笛卡尔坐标系实现
        samples = 100
        x = torch.linspace(x1, x2, samples, device=self.mu.device)
        y = torch.linspace(y1, y2, samples, device=self.mu.device)
        X, Y = torch.meshgrid(x, y, indexing='xy')
        points = torch.stack([X, Y], dim=-1)
        density = self._evaluate_density(points.reshape(-1, 2))
        dx = (x2 - x1) / (samples - 1)
        dy = (y2 - y1) / (samples - 1)
        return density.sum() * dx * dy


if __name__ == '__main__':
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 创建模型并移动到GPU
    model = GaussianMixtureModel(num_components=100).to(device)

    # 示例训练数据（假设我们有5个圆形区域及其对应的积分值）
    train_data = [
        {'x0': 0.0, 'y0': 0.0, 'r': 1.0, 'target': 0.4},
        {'x0': 2.0, 'y0': 1.0, 'r': 0.5, 'target': 0.08},
        {'x0': -1.0, 'y0': 0.5, 'r': 0.8, 'target': 0.01},
        {'x0': 0.5, 'y0': -0.5, 'r': 1.2, 'target': 0.5},
        {'x0': -2.0, 'y0': -1.0, 'r': 0.7, 'target': 0.01}
    ]

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # 训练循环
    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for sample in train_data:
            # 获取数据并转换为张量
            x0 = sample['x0']
            y0 = sample['y0']
            r = sample['r']
            target = torch.tensor(sample['target'], device=device)
            
            # 前向传播
            pred = model.integrateCircle(x0, y0, r)
            
            # 计算损失
            loss = (pred - target).pow(2)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # 打印统计信息
        avg_loss = total_loss / len(train_data)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")


    # 示例可视化代码
    def plot_density(model, x_range=(115.75, 117.25), y_range=(39.25, 41.25)):
        model.eval()
        with torch.no_grad():
            x = torch.linspace(*x_range, 100).to(model.mu.device)
            y = torch.linspace(*y_range, 100).to(model.mu.device)
            density = model(x, y).cpu().numpy()
            
        plt.figure(figsize=(10, 8))
        plt.imshow(density.T, origin='lower', extent=[*x_range, *y_range])
        plt.colorbar(label='Density')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('GMM Density Distribution')
        plt.show()

    # 调用可视化函数
    plot_density(model)

    print(torch.softmax(model.alpha_logits, dim=0))
    print(model.mu)