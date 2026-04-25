# src/InverseMethods/GenerativeRefiner_NoP3D.py

import torch
import numpy as np
from tqdm import tqdm


# 我们可以放在 main 脚本的顶部

import matplotlib.pyplot as plt
import os

def save_refinement_snapshot(ground_truth_points, reconstructed_points, epoch, output_dir, bounds):
    """
    为优化的特定epoch保存一张对比快照。
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    lon_bounds, lat_bounds = bounds['lon_bounds'], bounds['lat_bounds']
    
    # 绘制真实数据点 (作为参考基准)
    axes[0].scatter(ground_truth_points[:, 0], ground_truth_points[:, 1], s=1, alpha=0.5, c='blue')
    axes[0].set_title('Ground Truth')
    axes[0].set_xlim(lon_bounds)
    axes[0].set_ylim(lat_bounds)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # 绘制当前轮次的重建点云
    axes[1].scatter(reconstructed_points[:, 0], reconstructed_points[:, 1], s=1, alpha=0.5, c='green')
    axes[1].set_title(f'Reconstructed (Epoch {epoch})')
    axes[1].set_xlabel('Longitude')
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.suptitle(f'Generative Refinement Progress at Epoch {epoch}', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # 为总标题留出空间
    
    # --- 关键：确保输出目录存在，并按epoch命名文件 ---
    snapshot_dir = os.path.join(output_dir, 'snapshots')
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)
        
    # 文件名用0填充，便于后续按顺序合成GIF/视频
    # 例如：epoch_0000.png, epoch_0100.png
    output_path = os.path.join(snapshot_dir, f"epoch_{epoch:04d}.png")
    
    plt.savefig(output_path, dpi=150)
    # 关闭图形，防止在循环中打开过多窗口导致内存问题
    plt.close(fig)

# ==============================================================================
# 手动实现的辅助函数 (替代 PyTorch3D)
# ==============================================================================


def manual_chamfer_distance(p1, p2):
    """
    用纯 PyTorch 手动计算两个点云之间的 Chamfer Distance。
    输入 p1, p2 的形状应为 (N, D) 和 (M, D)。
    """
    # 计算 p1 和 p2 之间的成对距离矩阵
    # dists[i, j] = || p1[i] - p2[j] ||^2
    dists = torch.sum(p1**2, dim=1, keepdim=True) + \
            torch.sum(p2**2, dim=1, keepdim=True).t() - \
            2 * torch.matmul(p1, p2.t())
    
    # 确保距离不为负（由于浮点数精度问题可能发生）
    dists = torch.clamp_min(dists, 0)

    # 对于 p1 中的每个点，找到 p2 中的最近邻
    min_dists_1, _ = torch.min(dists, dim=1)
    
    # 对于 p2 中的每个点，找到 p1 中的最近邻
    min_dists_2, _ = torch.min(dists, dim=0)

    loss_1 = torch.mean(min_dists_1)
    loss_2 = torch.mean(min_dists_2)

    return loss_1 + loss_2

def manual_knn(queries, points, k):
    """
    用纯 PyTorch 手动实现 kNN 查找。
    返回 k 个最近邻的坐标。
    """
    # 计算查询点和所有点之间的成对距离
    # queries shape: (M, D), points shape: (N, D)
    dists_sq = torch.sum(queries**2, dim=1, keepdim=True) + \
               torch.sum(points**2, dim=1, keepdim=True).t() - \
               2 * torch.matmul(queries, points.t())
    
    dists_sq = torch.clamp_min(dists_sq, 0)
    
    # 找到 k 个最小距离的索引
    # _, topk_indices 的 shape: (M, k)
    _, topk_indices = torch.topk(dists_sq, k=k, dim=1, largest=False)

    # 根据索引收集邻居点
    # topk_indices 需要扩展维度以匹配 points 的索引
    # nn_points shape: (M, k, D)
    nn_points = points[topk_indices]
    
    return nn_points


# ==============================================================================
# 无 PyTorch3D 依赖的核心类
# ==============================================================================

class GenerativeRefiner:
    """
    生成式优化器的纯 PyTorch 实现，不依赖 PyTorch3D。
    """
    def __init__(self, real_query_results, num_points_to_gen, bounds, device='cuda:0', init_points=None):
        # ... (__init__ 的逻辑与之前几乎完全一样，只是准备数据的方式略有不同) ...
        self.device = device
        
        # 准备真实数据 (目标)，并立即发送到GPU
        # 注意：由于我们要循环计算loss，所以将 R_i 保存为列表
        self.target_queries_list = [torch.tensor(q, dtype=torch.float32, device=self.device) for q, r in real_query_results]
        self.target_results_R_list = [torch.tensor(r, dtype=torch.float32, device=self.device) for q, r in real_query_results]

        # 初始化伪数据 V'
        lon_min, lon_max = bounds['lon_bounds']
        lat_min, lat_max = bounds['lat_bounds']
        lon_points = torch.rand(num_points_to_gen, 1, device=self.device) * (lon_max - lon_min) + lon_min
        lat_points = torch.rand(num_points_to_gen, 1, device=self.device) * (lat_max - lat_min) + lat_min
        self.V_prime = torch.cat([lon_points, lat_points], dim=1)
        self.V_prime.requires_grad = True
        if init_points is not None:
            # 如果提供了初始点，则用它们来初始化 V_prime
            if isinstance(init_points, np.ndarray):
                init_points = torch.tensor(init_points, dtype=torch.float32, device=self.device)
            elif isinstance(init_points, torch.Tensor):
                init_points = init_points.to(self.device)
            self.V_prime.data = init_points
        print(f"无Pytorch3D反演器初始化完成。将在 {self.device} 上运行。")


    def refine(self, learning_rate=0.005, epochs=200, phase1_epochs=100, print_every=100,
               # 新增参数
               ground_truth_points_for_vis=None, 
               bounds_for_vis=None, 
               output_dir_for_vis=None
        ):
        """
        使用分阶段优化策略，先学密度，再做精调。
        """
        optimizer = torch.optim.AdamW([self.V_prime], lr=learning_rate)
        # 我们为整个过程设置一个总的学习率调度器
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.5)

        print("开始在GPU上进行【分阶段】生成式优化...")
        for epoch in tqdm(range(epochs), desc="Refining Points"):
            
            # --- 核心修改：根据当前epoch设置不同的损失权重 ---
            if epoch < phase1_epochs:
                # 阶段一：聚焦密度，L_Radius 和 L_Annulus 权重更高
                if epoch == 0: print("\n--- 进入阶段一：密度预训练 ---")
                lambda_cd = 0.1
                lambda_radius = 100.0
                lambda_annulus = 10.0
            else:
                # 阶段二：整体精调，L_CD 权重恢复
                if epoch == phase1_epochs: print("\n--- 进入阶段二：整体精调 ---")
                lambda_cd = 10.0
                lambda_radius = 5.0
                lambda_annulus = 0.1

            optimizer.zero_grad()
            total_loss = 0
            
            # (循环体内部的损失计算逻辑与之前完全相同)
            for i in range(len(self.target_queries_list)):
                query = self.target_queries_list[i]
                real_R_i = self.target_results_R_list[i]
                k_i = real_R_i.shape[0]

                fake_R_i = manual_knn(query.unsqueeze(0), self.V_prime, k=k_i).squeeze(0)
                
                # 计算各项损失
                loss_cd = manual_chamfer_distance(real_R_i, fake_R_i)
                
                real_radius = torch.max(torch.linalg.norm(real_R_i - query, dim=1))
                fake_radius = torch.max(torch.linalg.norm(fake_R_i - query, dim=1))
                loss_radius = (real_radius - fake_radius)**2
                
                real_sorted_dists = torch.sort(torch.linalg.norm(real_R_i - query, dim=1)).values
                fake_sorted_dists = torch.sort(torch.linalg.norm(fake_R_i - query, dim=1)).values
                loss_annulus = torch.sum((real_sorted_dists - fake_sorted_dists)**2)
                
                # 使用当前阶段的 lambda 权重进行加权
                current_query_loss = (
                    lambda_cd * loss_cd + 
                    lambda_radius * loss_radius + 
                    lambda_annulus * loss_annulus
                )
                total_loss += current_query_loss
            
            avg_loss = total_loss / len(self.target_queries_list)
            avg_loss.backward()
            optimizer.step()
            scheduler.step()

            if epoch % print_every == 0 or epoch == epochs - 1:
                print(f"\nEpoch {epoch}/{epochs}, Total Avg Loss: {avg_loss.item():.6f}, LR: {scheduler.get_last_lr()[0]:.6f}")
                if  ground_truth_points_for_vis is not None and \
                    bounds_for_vis is not None and \
                    output_dir_for_vis is not None:
                    
                    print(f"  -> 正在保存 epoch {epoch} 的可视化快照...")
                    # 将当前V'的数据复制到CPU并转为Numpy，用于绘图
                    current_reconstructed_points = self.V_prime.detach().cpu().numpy()
                    
                    # 调用我们准备好的绘图函数
                    save_refinement_snapshot(
                        ground_truth_points=ground_truth_points_for_vis,
                        reconstructed_points=current_reconstructed_points,
                        epoch=epoch,
                        output_dir=output_dir_for_vis,
                        bounds=bounds_for_vis
                    )
                
        print("优化完成！")
        return self.V_prime.detach().cpu().numpy()