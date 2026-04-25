# src/InverseMethods/GenerativeRefiner_Advanced.py

import torch
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt

# ==============================================================================
# 辅助函数 (保持不变)
# ==============================================================================

def save_refinement_snapshot(ground_truth_points, reconstructed_points, epoch, output_dir, bounds, model_name='Reconstruction'):
    """为优化的特定epoch保存一张对比快照。"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    lon_bounds, lat_bounds = bounds['lon_bounds'], bounds['lat_bounds']
    
    axes[0].scatter(ground_truth_points[:, 0], ground_truth_points[:, 1], s=1, alpha=0.5, c='blue')
    axes[0].set_title('Ground Truth')
    axes[0].set_xlim(lon_bounds)
    axes[0].set_ylim(lat_bounds)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    axes[1].scatter(reconstructed_points[:, 0], reconstructed_points[:, 1], s=1, alpha=0.5, c='green')
    axes[1].set_title(f'{model_name} (Epoch {epoch})')
    axes[1].set_xlabel('Longitude')
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.suptitle(f'Generative Refinement Progress at Epoch {epoch}', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    snapshot_dir = os.path.join(output_dir, 'snapshots')
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)
        
    output_path = os.path.join(snapshot_dir, f"epoch_{epoch:04d}.png")
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

def manual_chamfer_distance(p1, p2):
    """用纯 PyTorch 手动计算两个点云之间的 Chamfer Distance。"""
    dists = torch.sum(p1**2, dim=1, keepdim=True) + \
            torch.sum(p2**2, dim=1, keepdim=True).t() - \
            2 * torch.matmul(p1, p2.t())
    dists = torch.clamp_min(dists, 0)
    min_dists_1, _ = torch.min(dists, dim=1)
    min_dists_2, _ = torch.min(dists, dim=0)
    return torch.mean(min_dists_1) + torch.mean(min_dists_2)

def manual_knn(queries, points, k):
    """用纯 PyTorch 手动实现 kNN 查找，返回k个最近邻的坐标和距离平方。"""
    dists_sq = torch.sum(queries**2, dim=1, keepdim=True) + \
               torch.sum(points**2, dim=1, keepdim=True).t() - \
               2 * torch.matmul(queries, points.t())
    dists_sq = torch.clamp_min(dists_sq, 0)
    
    topk_dists_sq, topk_indices = torch.topk(dists_sq, k=k, dim=1, largest=False)
    nn_points = points[topk_indices]
    
    return nn_points, topk_dists_sq


# ==============================================================================
# 1. 基类：定义通用的优化流程
# ==============================================================================

class BaseGenerativeRefiner:
    """
    生成式优化器的基类。
    定义了通用的优化循环、初始化、数据加载和可视化逻辑。
    将损失计算和权重获取抽象化，由子类实现。
    【新增】集成了残差优化模式。
    """
    def __init__(self, real_query_results, num_points_to_gen, bounds, device='cuda:0', 
                 init_points=None, residual_mode=False): # ==> 1. 新增 residual_mode 参数
        self.device = device
        self.model_name = self.__class__.__name__
        self.residual_mode = residual_mode

        # 准备真实数据 (目标)
        self.target_queries_list = [torch.tensor(q, dtype=torch.float32, device=self.device) for q, r in real_query_results]
        self.target_results_R_list = [torch.tensor(r, dtype=torch.float32, device=self.device) for q, r in real_query_results]

        # ==> 2. 根据模式决定初始化方式
        if self.residual_mode:
            # --- 残差模式 ---
            if init_points is None:
                raise ValueError("Residual mode requires an initial point cloud (init_points).")
            
            # 将初始点云作为固定的“锚点”，不参与梯度计算
            init_points_tensor = self._to_tensor(init_points)
            self.init_points_anchor = init_points_tensor.detach()
            
            # 我们要优化的参数是“位移量”，初始化为全零
            self.delta_V_prime = torch.zeros_like(self.init_points_anchor, requires_grad=True)
            print(f"反演器 '{self.model_name}' 已在【残差模式】下初始化。")

        else:
            # --- 原始的绝对坐标模式 ---
            if init_points is not None:
                init_points_tensor = self._to_tensor(init_points)
                self.V_prime = init_points_tensor.clone().detach().requires_grad_(True)
            else:
                lon_min, lon_max = bounds['lon_bounds']
                lat_min, lat_max = bounds['lat_bounds']
                lon_points = torch.rand(num_points_to_gen, 1, device=self.device) * (lon_max - lon_min) + lon_min
                lat_points = torch.rand(num_points_to_gen, 1, device=self.device) * (lat_max - lat_min) + lat_min
                self.V_prime = torch.cat([lon_points, lat_points], dim=1).requires_grad_(True)
            print(f"反演器 '{self.model_name}' 已在【绝对坐标模式】下初始化。")
    
    def _to_tensor(self, points):
        """辅助函数，将Numpy数组或Tensor统一转换为设备上的Tensor。"""
        if isinstance(points, np.ndarray):
            return torch.tensor(points, dtype=torch.float32, device=self.device)
        return points.to(self.device)

    def _get_loss_weights(self, epoch, phase1_epochs):
        """【待子类实现】根据当前epoch返回各项损失的权重。"""
        raise NotImplementedError("子类必须实现 _get_loss_weights 方法")

    def _calculate_losses(self, real_R_i, fake_R_i, query, **kwargs):
        """【待子类实现】计算所有损失项。"""
        raise NotImplementedError("子类必须实现 _calculate_losses 方法")

    def refine(self, learning_rate=0.005, epochs=200, phase1_epochs=100, print_every=100,
                 ground_truth_points_for_vis=None, bounds_for_vis=None, output_dir_for_vis=None,
                 **kwargs):
        """通用的优化循环。"""
        
        # ==> 3. 根据模式决定优化哪个参数
        if self.residual_mode:
            params_to_optimize = [self.delta_V_prime]
        else:
            params_to_optimize = [self.V_prime]
        
        optimizer = torch.optim.AdamW(params_to_optimize, lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.5)

        print(f"开始在GPU上使用 '{self.model_name}' 模型进行【分阶段】生成式优化...")
        for epoch in tqdm(range(epochs), desc=f"Refining ({self.model_name})"):
            
            # 根据模式动态构建当前的点云
            if self.residual_mode:
                current_V_prime = self.init_points_anchor + self.delta_V_prime
            else:
                current_V_prime = self.V_prime

            # --- 可视化和日志 ---
            # 我把这部分移到了循环的开始，这样第0个epoch的初始状态也能被绘制出来
            if epoch % print_every == 0 or epoch == epochs - 1:
                print(f"\nEpoch {epoch}/{epochs}, LR: {scheduler.get_last_lr()[0]:.6f}")
                if all([ground_truth_points_for_vis is not None, bounds_for_vis is not None, output_dir_for_vis is not None]):
                    print(f"  -> 正在保存 epoch {epoch} 的可视化快照...")
                    # 使用 current_V_prime 进行可视化
                    reconstructed_for_vis = current_V_prime.detach().cpu().numpy()
                    save_refinement_snapshot(
                        ground_truth_points=ground_truth_points_for_vis,
                        reconstructed_points=reconstructed_for_vis,
                        epoch=epoch,
                        output_dir=output_dir_for_vis,
                        bounds=bounds_for_vis,
                        model_name=self.model_name
                    )

            # --- 核心优化逻辑 (与之前基本一致) ---
            loss_weights = self._get_loss_weights(epoch, phase1_epochs)
            optimizer.zero_grad()
            total_loss = 0
            
            for i in range(len(self.target_queries_list)):
                query = self.target_queries_list[i]
                real_R_i = self.target_results_R_list[i]
                k_i = real_R_i.shape[0]

                # ==> 4. 使用动态构建的 current_V_prime 进行kNN查找
                fake_R_i, _ = manual_knn(query.unsqueeze(0), current_V_prime, k=k_i)
                fake_R_i = fake_R_i.squeeze(0)
                
                losses_dict = self._calculate_losses(real_R_i, fake_R_i, query, **kwargs)
                current_query_loss = sum(loss_weights[key] * losses_dict[key] for key in loss_weights if key in losses_dict)
                total_loss += current_query_loss
            
            avg_loss = total_loss / len(self.target_queries_list)
            
            # 在打印日志之前计算损失值
            if epoch % print_every == 0 or epoch == epochs - 1:
                print(f"   Total Avg Loss: {avg_loss.item():.6f}")

            avg_loss.backward()
            optimizer.step()
            scheduler.step()

        print("优化完成！")
        
        # ==> 5. 返回最终结果时也要注意区分模式
        if self.residual_mode:
            final_points = (self.init_points_anchor + self.delta_V_prime).detach().cpu().numpy()
        else:
            final_points = self.V_prime.detach().cpu().numpy()
        return final_points


# ==============================================================================
# 2. 原始模型的子类实现
# ==============================================================================

class GenerativeRefiner(BaseGenerativeRefiner):
    """
    实现了原始三项损失函数的子类。
    """
    def _get_loss_weights(self, epoch, phase1_epochs):
        if epoch < phase1_epochs:
            if epoch == 0: print("\n--- [Original Model] 进入阶段一：密度预训练 ---")
            return {'cd': 0.1, 'radius': 100.0, 'annulus': 10.0}
        else:
            if epoch == phase1_epochs: print("\n--- [Original Model] 进入阶段二：整体精调 ---")
            return {'cd': 10.0, 'radius': 5.0, 'annulus': 0.1}

    def _calculate_losses(self, real_R_i, fake_R_i, query, **kwargs):
        # Chamfer Distance
        loss_cd = manual_chamfer_distance(real_R_i, fake_R_i)
        
        # Radius Loss
        real_radius = torch.max(torch.linalg.norm(real_R_i - query, dim=1))
        fake_radius = torch.max(torch.linalg.norm(fake_R_i - query, dim=1))
        loss_radius = (real_radius - fake_radius)**2
        
        # Annulus Loss
        real_sorted_dists = torch.sort(torch.linalg.norm(real_R_i - query, dim=1)).values
        fake_sorted_dists = torch.sort(torch.linalg.norm(fake_R_i - query, dim=1)).values
        loss_annulus = torch.sum((real_sorted_dists - fake_sorted_dists)**2)
        
        return {'cd': loss_cd, 'radius': loss_radius, 'annulus': loss_annulus}


# ==============================================================================
# 3. 新的、带局部一致性损失的子类
# ==============================================================================

class LocalConsistencyRefiner(GenerativeRefiner): # 继承自Original，复用其损失计算
    """
    在原始模型基础上，增加了“局部一致性损失” (L_local) 的增强版子类。
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 可以在这里设置 k_local 的默认值，或从 kwargs 获取
        self.k_local = kwargs.get('k_local', 3) # 默认为3
        print(f"  -> LocalConsistencyRefiner 使用 k_local = {self.k_local}")

    def _get_local_descriptors(self, points_set):
        """
        辅助函数：计算一个点集中每个点的局部环境描述符（平均邻居距离）。
        points_set: (k, D) 的张量
        """
        # 计算点集内部的成对距离
        dists_sq = torch.sum(points_set**2, dim=1, keepdim=True) + \
                torch.sum(points_set**2, dim=1, keepdim=True).t() - \
                2 * torch.matmul(points_set, points_set.t())
        dists = torch.sqrt(torch.clamp_min(dists_sq, 0)) # shape: (k, k)

        # ==========================================================
        # ===>               解决方案在这里                  <===
        # ==========================================================
        # 不要直接在 dists 上操作，因为它需要用于反向传播。
        # 创建一个克隆体，在克隆体上进行修改。
        dists_for_topk = dists.clone()
        dists_for_topk.fill_diagonal_(float('inf')) # 在克隆体上进行原地操作是安全的
        # ==========================================================
        
        # k_local 不能大于点集中的其他点数
        actual_k_local = min(self.k_local, dists_for_topk.shape[1] - 1)
        if actual_k_local <= 0: # 如果结果集只有一个点
            return torch.zeros(points_set.shape[0], device=self.device)

        # 使用修改后的克隆体来查找最近邻
        topk_dists, _ = torch.topk(dists_for_topk, k=actual_k_local, dim=1, largest=False)
        
        # 返回每个点的局部平均距离作为描述符
        return torch.mean(topk_dists, dim=1)

    def _calculate_losses(self, real_R_i, fake_R_i, query, **kwargs):
        # 1. 首先，调用父类的方法计算基础的三项损失
        losses = super()._calculate_losses(real_R_i, fake_R_i, query)
        
        # 2. 接着，计算新的局部一致性损失
        # 为了建立对应关系，我们需要按到query的距离对点进行排序
        real_dists_to_q = torch.linalg.norm(real_R_i - query, dim=1)
        real_sorted_indices = torch.argsort(real_dists_to_q)
        sorted_real_R_i = real_R_i[real_sorted_indices]

        fake_dists_to_q = torch.linalg.norm(fake_R_i - query, dim=1)
        fake_sorted_indices = torch.argsort(fake_dists_to_q)
        sorted_fake_R_i = fake_R_i[fake_sorted_indices]
        
        # 为排序后的真实点集和伪点集计算局部环境描述符
        real_local_descriptors = self._get_local_descriptors(sorted_real_R_i)
        fake_local_descriptors = self._get_local_descriptors(sorted_fake_R_i)
        
        # 计算描述符之间的MSE作为损失
        loss_local = torch.mean((real_local_descriptors - fake_local_descriptors)**2)
        
        # 3. 将新损失添加到字典中
        losses['local'] = loss_local
        
        return losses

    def _get_loss_weights(self, epoch, phase1_epochs):
        # 同样采用分阶段策略，但在第二阶段给 L_local 一个高权重
        if epoch < phase1_epochs:
            if epoch == 0: print("\n--- [Local Model] 进入阶段一：密度预训练 ---")
            return {'cd': 0.1, 'radius': 10.0, 'annulus': 10.0, 'local': 1.0} # 阶段一可以给一个很小的权重
        else:
            if epoch == phase1_epochs: print("\n--- [Local Model] 进入阶段二：局部结构精调 ---")
            # 在第二阶段，local loss变得至关重要，用于微调
            return {'cd': 0.0, 'radius': 1.0, 'annulus': 0.1, 'local': 0.1}