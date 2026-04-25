# src/InverseMethods/GenerativeRefiner_Advanced.py

from time import sleep, time
import torch
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import collections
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
    plt.savefig(output_path, dpi=300)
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
        lon_min, lon_max = bounds['lon_bounds']
        lat_min, lat_max = bounds['lat_bounds']
        if self.residual_mode:
            # --- 残差模式 ---
            if init_points is None:
                init_points_tensor = torch.cat([
                    torch.rand(num_points_to_gen, 1, device=self.device) * (lon_max - lon_min) + lon_min,
                    torch.rand(num_points_to_gen, 1, device=self.device) * (lat_max - lat_min) + lat_min
                ], dim=1)
            else:
                init_points_tensor = self._to_tensor(init_points)
            self.init_points_anchor = init_points_tensor.detach()
            self.delta_V_prime = torch.zeros_like(self.init_points_anchor, requires_grad=True)
            print(f"反演器 '{self.model_name}' 已在【残差模式】下初始化。")
        else:
            # --- 原始的绝对坐标模式 ---
            if init_points is not None:
                init_points_tensor = self._to_tensor(init_points)
                self.V_prime = init_points_tensor.clone().detach().requires_grad_(True)
            else:
                self.V_prime = torch.cat([
                    torch.rand(num_points_to_gen, 1, device=self.device) * (lon_max - lon_min) + lon_min,
                    torch.rand(num_points_to_gen, 1, device=self.device) * (lat_max - lat_min) + lat_min
                ], dim=1).requires_grad_(True)
            print(f"反演器 '{self.model_name}' 已在【绝对坐标模式】下初始化。")
        

        # 增加时间统计功能
        self.loss_function_time = 0.0
        self.loss_backward_time = 0.0
    
    def _to_tensor(self, points):
        """辅助函数，将Numpy数组或Tensor统一转换为设备上的Tensor。"""
        if isinstance(points, np.ndarray):
            return torch.tensor(points, dtype=torch.float32, device=self.device)
        return points.to(self.device)

    def _get_loss_weights(self, epoch, phase1_epochs):
        """【待子类实现】根据当前epoch返回各项损失的权重。"""
        raise NotImplementedError("子类必须实现 _get_loss_weights 方法")

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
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
        
        optimizer = None
        if self.residual_mode:
            optimizer = torch.optim.AdamW(params_to_optimize, lr=learning_rate, weight_decay=1e-4)

        else:
            optimizer = torch.optim.AdamW(params_to_optimize, lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.5)

        print(f"开始在GPU上使用 '{self.model_name}' 模型进行【分阶段】生成式优化...")
        # 新增：记录初始点云（epoch 0）
        if self.residual_mode:
            initial_V = self.init_points_anchor.clone().detach().cpu().numpy()
        else:
            initial_V = self.V_prime.clone().detach().cpu().numpy()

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
                    # 新增：保存点云数据到 output_dir_for_vis/pointdata/epoch_xxxx.npy
                    pointdata_dir = os.path.join(output_dir_for_vis, 'pointdata')
                    if not os.path.exists(pointdata_dir):
                        os.makedirs(pointdata_dir)
                    np.save(os.path.join(pointdata_dir, f"epoch_{epoch:04d}.npy"), reconstructed_for_vis)
                    print(f"  -> 已保存点云数据到 {os.path.join(pointdata_dir, f'epoch_{epoch:04d}.npy')}")
            
            t0 = time()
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
                
                losses_dict = self._calculate_losses(real_R_i, fake_R_i, query, current_V_prime=current_V_prime, **kwargs)
                current_query_loss = sum(loss_weights[key] * losses_dict[key] for key in loss_weights if key in losses_dict)
                total_loss += current_query_loss
            
            avg_loss = total_loss / len(self.target_queries_list)
            t1 = time()
            # 在打印日志之前计算损失值
            if epoch % print_every == 0 or epoch == epochs - 1:
                print(f"   Total Avg Loss: {avg_loss.item():.6f}")
            self.loss_function_time += (t1 - t0)
            t0 = time()
            avg_loss.backward()
            optimizer.step()
            scheduler.step()
            t1 = time()
            self.loss_backward_time += (t1 - t0)

        print("优化完成！")
        
        
        # ==> 5. 返回最终结果时也要注意区分模式
        if self.residual_mode:
            final_points = (self.init_points_anchor + self.delta_V_prime).detach().cpu().numpy()
        else:
            final_points = self.V_prime.detach().cpu().numpy()
        # 新增：保存 epoch0 与最终 epoch 的对比图
        if bounds_for_vis is not None and output_dir_for_vis is not None:
            try:
                comp_dir = os.path.join(output_dir_for_vis, 'comparisons')
                if not os.path.exists(comp_dir):
                    os.makedirs(comp_dir)
                fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
                lon_bounds, lat_bounds = bounds_for_vis['lon_bounds'], bounds_for_vis['lat_bounds']
                axes[0].scatter(initial_V[:, 0], initial_V[:, 1], s=1, alpha=0.5, c='orange')
                axes[0].set_title('Initial (Epoch 0)')
                axes[0].set_xlim(lon_bounds)
                axes[0].set_ylim(lat_bounds)
                axes[0].set_xlabel('Longitude')
                axes[1].scatter(final_points[:, 0], final_points[:, 1], s=1, alpha=0.5, c='green')
                axes[1].set_title(f'Final (Epoch {epochs-1})')
                axes[1].set_xlabel('Longitude')
                for ax in axes:
                    ax.grid(True, linestyle='--', alpha=0.5)
                plt.suptitle(f'Epoch 0 vs Final Epoch Comparison ({self.model_name})', fontsize=16)
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                comp_path = os.path.join(comp_dir, f"{self.model_name}_epoch0_vs_final.png")
                plt.savefig(comp_path, dpi=300)
                plt.close(fig)
                # 新增：保存最终点云数据到 output_dir_for_vis/pointdata/final_points.npy
                pointdata_dir = os.path.join(output_dir_for_vis, 'pointdata')
                if not os.path.exists(pointdata_dir):
                    os.makedirs(pointdata_dir)
                np.save(os.path.join(pointdata_dir, "final_points.npy"), final_points)
                print(f"已保存最终点云数据到 {os.path.join(pointdata_dir, 'final_points.npy')}")
            except Exception as e:
                print(f"Warning: failed to save epoch comparison plot: {e}")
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
            return {'cd': 1.0, 'radius': 0.1, 'annulus': 5.0}

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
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
        self.k_local = kwargs.get('k_local', 6) # 默认为3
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
        # 防止负值和除零错误
        epsilon = 1e-6 # 防止除零错误
        dists = torch.sqrt(torch.clamp_min(dists_sq, 0) + epsilon) # shape: (k, k)

        # ==========================================================
        # ===>               解决方案在这里                  <===
        # ==========================================================
        # 不要直接在 dists 上操作，因为它需要用于反向传播。
        # 创建一个克隆体，在克 clone体上进行修改。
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

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        # 1. 首先，调用父类的方法计算基础的三项损失
        losses = super()._calculate_losses(real_R_i, fake_R_i, query, current_V_prime=current_V_prime, **kwargs)

        #2. 接着，计算新的局部一致性损失
        #为了建立对应关系，我们需要按到query的距离对点进行排序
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
            return {'cd': 10.0, 'radius': 0.1, 'annulus': 10.0, 'local': 0.05} # 阶段一可以给一个很小的权重
        else:
            if epoch == phase1_epochs: print("\n--- [Local Model] 进入阶段二：局部结构精调 ---")
            # 在第二阶段，local loss变得至关重要，用于微调
            return {'cd': 10.0, 'radius': 0.1, 'annulus': 10.0, 'local': 5.0}
        

# ==============================================================================
# 4. 终极模型：带空洞损失的子类
# ==============================================================================

class EmptySpaceRefiner(LocalConsistencyRefiner): # 继承自我们最好的模型
    """
    在 LocalConsistencyRefiner 基础上，增加了“空洞损失” (L_empty) 的终极版子类。
    它拥有全部五种约束力。
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print(f"  -> EmptySpaceRefiner 已激活，将计算空洞损失。")

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        # 1. 首先，调用父类的方法计算之前的所有损失 (cd, radius, annulus, local)
        losses = super()._calculate_losses(real_R_i, fake_R_i, query, current_V_prime=current_V_prime, **kwargs)
        
        # 2. 接着，计算新的“空洞损失” (L_empty)
        with torch.no_grad(): # 真实半径的计算不应影响梯度
            real_radius = torch.max(torch.linalg.norm(real_R_i - query, dim=1))

        # 计算 V' 中所有点到查询中心的距离
        all_dists_from_q = torch.linalg.norm(current_V_prime - query, dim=1)
        
        # 找到 V' 中 k_i 个最近邻的索引 (这些是“合法”的点)
        # 我们通过对距离取负再找top-k来高效地找到k个最小距离的索引
        _, topk_indices = torch.topk(-all_dists_from_q, k=real_R_i.shape[0])

        # 创建一个掩码，标记所有“非法入侵”到“禁区”圆盘内的点
        # 首先，找到所有在禁区内的点
        is_inside_mask = all_dists_from_q < real_radius
        # 然后，将合法的kNN点从入侵者中排除
        is_inside_mask[topk_indices] = False
        
        # 计算这些“入侵者”点离禁区边界的距离（即“入侵深度”）
        # 我们只关心那些 is_inside_mask 为 True 的点
        violation_depths = real_radius - all_dists_from_q[is_inside_mask]
        
        # 空洞损失是所有入侵深度的总和（或平均值）
        # 使用 .sum() 可以给模型更强的信号
        loss_empty = torch.sum(violation_depths)
        
        # 3. 将新损失添加到字典中
        losses['empty'] = loss_empty
        
        return losses

    def _get_loss_weights(self, epoch, phase1_epochs):
        # 继承父类的权重设置，并加入 empty 项
        weights = super()._get_loss_weights(epoch, phase1_epochs)
        
        # 为 empty loss 设置权重。它作为一种“排斥力”，在整个过程都应该有效。
        # 它的值需要实验确定，可以从一个与 cd 权重相当的值开始。
        weights['empty'] = 10.0 
        
        return weights


# ==============================================================================
# 5. 带有 TV 正则化损失的子类
# ==============================================================================

class TVRegularizedRefiner(EmptySpaceRefiner):
    """
    在 EmptySpaceRefiner 基础上，加入多种 TV 正则化：网格、KDE 和图 TV。
    """
    def __init__(self, *args, lambda_tv=0.02, grid_size=200,
                  use_kde_tv=False, kde_bandwidth=None,
                  use_graph_tv=False, k_graph=6,
                  **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_tv = lambda_tv
        self.grid_size = grid_size
        self.use_kde_tv = use_kde_tv
        self.kde_bandwidth = kde_bandwidth
        self.use_graph_tv = use_graph_tv
        self.k_graph = k_graph
        # 标志位，是否已打印自动估算的 kde 带宽
        self._printed_kde_h = False
        # 构建激活信息
        msg = f"  -> TVRegularizedRefiner 已激活: lambda_tv={lambda_tv}, grid_size={grid_size}"
        if use_kde_tv:
            bw = kde_bandwidth if kde_bandwidth is not None else 'auto'
            msg += f", use_kde_tv=True, kde_bandwidth={bw}"
        if use_graph_tv:
            msg += f", use_graph_tv=True, k_graph={k_graph}"
        print(msg)

    def compute_tv_loss(self, point_cloud):
        """
        根据模式选取：KDE 连续 TV、Graph TV 或离散网格 TV。
        """
        if self.use_kde_tv:
            return self.compute_kde_tv_loss(point_cloud)
        if self.use_graph_tv:
            return self.compute_graph_tv_loss(point_cloud)
        # 离散网格 TV
        coords = point_cloud.detach().cpu().numpy()
        H, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=self.grid_size)
        d = torch.tensor(H, dtype=torch.float32, device=self.device)
        tv_x = torch.sum(torch.abs(d[:, 1:] - d[:, :-1]))
        tv_y = torch.sum(torch.abs(d[1:, :] - d[:-1, :]))
        return tv_x + tv_y

    def estimate_silverman_bandwidth(self, point_cloud):
        """
        Silverman 经验带宽 (2D): h = 1.06 * sigma * N^{-1/6}
        """
        p = point_cloud
        N = p.shape[0]
        std = torch.std(p, dim=0, unbiased=True)
        sigma = torch.mean(std)
        return 1.06 * sigma * (N ** (-1/6))

    def compute_kde_tv_loss(self, point_cloud, k_kde=30):
        """
        局部 kNN-KDE 连续 TV 实现。
        """
        p = point_cloud
        N = p.shape[0]
        # 带宽估算及打印
        if self.kde_bandwidth is None:
            h = self.estimate_silverman_bandwidth(p)
            if not self._printed_kde_h:
                print(f"TVRegularizedRefiner: auto-estimated kde_bandwidth h = {h:.4f}")
                self._printed_kde_h = True
        else:
            h = self.kde_bandwidth
        # 局部邻居
        dists = torch.cdist(p, p)
        idx = torch.topk(dists, k=k_kde+1, dim=1, largest=False).indices[:, 1:]
        nbrs = p[idx]  # [N, k_kde, 2]
        diffs = p.unsqueeze(1) - nbrs
        K = torch.exp(-torch.sum(diffs**2, dim=-1) / (2 * h * h))
        grads = -(diffs / (h * h)) * K.unsqueeze(-1)
        grad_density = grads.sum(dim=1) / N
        return torch.sum(torch.abs(grad_density))

    def compute_graph_tv_loss(self, point_cloud):
        """
        基于 kNN 图的 TV：邻居坐标的 L1 距离总和。
        """
        p = point_cloud
        dists = torch.cdist(p, p)
        _, idx = torch.topk(-dists, k=self.k_graph+1, dim=1)
        nbrs = p[idx[:, 1:]]
        diffs = p.unsqueeze(1) - nbrs
        return torch.sum(torch.abs(diffs))

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        losses = super()._calculate_losses(real_R_i, fake_R_i, query, current_V_prime=current_V_prime, **kwargs)
        losses['tv'] = self.compute_tv_loss(current_V_prime)
        return losses

    def _get_loss_weights(self, epoch, phase1_epochs):
        weights = super()._get_loss_weights(epoch, phase1_epochs)
        weights['tv'] = self.lambda_tv
        return weights
    

# ==============================================================================
# 新增：基于二维Wasserstein距离的生成式重建器
# ==============================================================================
# from geomloss import SamplesLoss
# class WDistanceRefiner(BaseGenerativeRefiner):
#     """
#     使用二维Wasserstein距离（Sinkhorn算法）作为唯一损失函数的子类。
#     支持对伪结果点数大于真实结果点数时的惩罚。
#     """
#     def __init__(self, real_query_results, num_points_to_gen, bounds, device='cuda:0',
#                  init_points=None, residual_mode=False, sinkhorn_blur=0.1, penalty_C=1.0,
#                  sinkhorn_scaling=0.0):
#         super().__init__(real_query_results, num_points_to_gen, bounds,
#                          device=device, init_points=init_points, residual_mode=residual_mode)
#         # 初始化Sinkhorn距离计算器 (Wasserstein距离)
#         # 仅在 scaling>0 时传递该参数，以避免 log(0) 警告
#         if sinkhorn_scaling and sinkhorn_scaling > 0:
#             self.emd_loss = SamplesLoss("sinkhorn", p=2, blur=sinkhorn_blur, scaling=sinkhorn_scaling)
#         else:
#             self.emd_loss = SamplesLoss("sinkhorn", p=2, blur=sinkhorn_blur)
#         self.penalty_C = penalty_C
#         print(f"WDistanceRefiner 已初始化，sinkhorn_blur={sinkhorn_blur}, scaling={sinkhorn_scaling if sinkhorn_scaling>0 else 'default'}, penalty_C={penalty_C}")

#     def _get_loss_weights(self, epoch, phase1_epochs):
#         if epoch == 0:
#             print("\n--- [WDistanceRefiner] 仅使用二维Wasserstein距离 ---")
#         return {'w_distance': 1.0}

#     def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
#         # 计算二维Wasserstein距离（Sinkhorn）
#         # 只取real_R_i中fake_R_i那么多点运算，不对全部的点进行运算
#         k_fake = fake_R_i.shape[0]
#         k_real = real_R_i.shape[0]

#         if k_real > k_fake:
#             # 从 real_R_i 中随机采样 k_fake 个点
#             indices = torch.randperm(k_real)[:k_fake]
#             real_R_i_sampled = real_R_i[indices]
#         else:
#             real_R_i_sampled = real_R_i

#         loss_w = self.emd_loss(real_R_i_sampled, fake_R_i)

#         # 惩罚项可以保持不变
#         extra = max(0, int(k_fake - k_real))
#         penalty = self.penalty_C * extra

#         return {'w_distance': loss_w + penalty}

import ot
class WDistanceRefiner(BaseGenerativeRefiner):
    """
    【最终版】使用 POT 和范围查询的 Refiner。
    - 根据真实查询结果确定半径，进行范围查询。
    - 使用向量化加速距离计算。
    - 正确处理点集数量不匹配，并施加惩罚。
    """
    
    # ======================================================================
    #   方法 1: __init__ (修正版)
    # ======================================================================
    def __init__(self, real_query_results, num_points_to_gen, bounds, device='cuda:0',
                 init_points=None, residual_mode=False, 
                 sinkhorn_reg=0.05,
                 penalty_C=1.0,      # 惩罚系数
                 empty_penalty=10.0): # 区域内无点时的惩罚
        super().__init__(real_query_results, num_points_to_gen, bounds,
                         device=device, init_points=init_points, residual_mode=residual_mode)
        
        self.sinkhorn_reg = sinkhorn_reg
        self.penalty_C = penalty_C
        self.empty_penalty = empty_penalty
        # 修改类名以匹配
        print(f"WDistanceRefiner 已初始化 (范围查询模式)，sinkhorn_reg={sinkhorn_reg}, penalty_C={penalty_C}")

    # _get_loss_weights 方法保持不变
    def _get_loss_weights(self, epoch, phase1_epochs):
        if epoch == 0:
            print("\n--- [WDistanceRefiner] 使用范围查询的Wasserstein距离 ---")
        return {'w_distance': 1.0}

    # ======================================================================
    #   方法 2: _calculate_losses (修正版)
    # ======================================================================
    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        k_real = real_R_i.shape[0]
        k_fake = fake_R_i.shape[0]

        # 特殊情况：如果范围内一个生成的点都没有，给予一个固定的大惩罚
        if k_fake == 0:
            return {'w_distance': torch.tensor(self.empty_penalty, device=self.device, requires_grad=True)}

        # 使用均匀权重，ot.sinkhorn2 会自动处理总质量归一化
        weights_real = torch.ones(k_real, device=self.device) / k_real
        weights_fake = torch.ones(k_fake, device=self.device) / k_fake
        
        # 计算成本矩阵
        M = torch.cdist(real_R_i, fake_R_i, p=2)**2
        
        # 计算 W 距离
        loss_w = ot.sinkhorn2(weights_real, weights_fake, M, self.sinkhorn_reg)
        
        # 惩罚项：当生成的点过多时施加惩罚。使用 torch.relu 保证可导且非负。
        penalty = self.penalty_C * torch.relu(torch.tensor(k_fake - k_real, dtype=torch.float32, device=self.device))
        
        return {'w_distance': loss_w + penalty}
    
    # ======================================================================
    #   方法 3: refine (重写基类方法)
    # ======================================================================
    def refine(self, learning_rate=0.005, epochs=200, phase1_epochs=100, print_every=100,
             ground_truth_points_for_vis=None, bounds_for_vis=None, output_dir_for_vis=None,
             **kwargs):
        """
        【最终版】：实现基于范围查询的优化，并对距离计算进行向量化。
        """
        
        # === 1. 初始化优化器和调度器 ===
        if self.residual_mode:
            params_to_optimize = [self.delta_V_prime]
        else:
            params_to_optimize = [self.V_prime]
        
        optimizer = torch.optim.AdamW(params_to_optimize, lr=learning_rate, weight_decay=1e-4 if self.residual_mode else 0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.5)

        # === 2. 预处理：提前计算好所有查询的半径 ===
        all_queries = torch.stack(self.target_queries_list)
        radii = []
        for i in range(len(all_queries)):
            q = self.target_queries_list[i].unsqueeze(0)
            r = self.target_results_R_list[i]
            if r.shape[0] > 0:
                radius = torch.max(torch.cdist(q, r))
            else:
                radius = torch.tensor(0.0, device=self.device) # 如果真实结果为空，半径为0
            radii.append(radius)
        radii_tensor = torch.stack(radii).unsqueeze(1) # Shape: (num_queries, 1)
        
        print(f"开始在GPU上使用 '{self.model_name}' 模型进行【范围查询】优化...")

        # ... (用于可视化的 initial_V 部分不变) ...
        if self.residual_mode:
            initial_V = self.init_points_anchor.clone().detach().cpu().numpy()
        else:
            initial_V = self.V_prime.clone().detach().cpu().numpy()
            
        # === 3. 主优化循环 ===
        for epoch in tqdm(range(epochs), desc=f"Refining ({self.model_name})"):
            if self.residual_mode:
                current_V_prime = self.init_points_anchor + self.delta_V_prime
            else:
                current_V_prime = self.V_prime

            # ... (可视化和日志部分，和您原来的代码一样) ...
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
                    # 新增：保存点云数据到 output_dir_for_vis/pointdata/epoch_xxxx.npy
                    pointdata_dir = os.path.join(output_dir_for_vis, 'pointdata')
                    if not os.path.exists(pointdata_dir):
                        os.makedirs(pointdata_dir)
                    np.save(os.path.join(pointdata_dir, f"epoch_{epoch:04d}.npy"), reconstructed_for_vis)
                    print(f"  -> 已保存点云数据到 {os.path.join(pointdata_dir, f'epoch_{epoch:04d}.npy')}")
            optimizer.zero_grad()
            t0 = time()
            # === 4. 向量化距离计算 + 循环计算损失 ===
            # 一次性计算所有查询点到所有虚拟点的距离
            dist_matrix = torch.cdist(all_queries, current_V_prime)
            # 使用广播一次性找到所有落在半径内的点的掩码
            is_inside_mask = dist_matrix <= radii_tensor

            total_loss = 0
            # 增加容错机制
            try:
                # 逐个查询计算损失 (因为每个查询筛选出的点数不同)
                for i in range(len(self.target_queries_list)):
                    # 从预计算的掩码中，获取当前查询对应的虚拟点
                    fake_R_i = current_V_prime[is_inside_mask[i]]
                    # print(fake_R_i)
                    # sleep(10000)
                    # 调用子类实现的 _calculate_losses 方法
                    losses_dict = self._calculate_losses(
                        real_R_i=self.target_results_R_list[i], 
                        fake_R_i=fake_R_i, 
                        query=self.target_queries_list[i], 
                        current_V_prime=current_V_prime, 
                        **kwargs
                    )
                    # 假设 loss_weights['w_distance'] 始终为 1.0
                    total_loss += losses_dict['w_distance']

                # print("开始反向传播")
                # === 5. 反向传播和参数更新 ===
                avg_loss = total_loss / len(self.target_queries_list)
                t1 = time()
                self.loss_function_time += (t1 - t0)
                t0 = time()
                avg_loss.backward()
                optimizer.step()
                scheduler.step()
                t1 = time()
                self.loss_backward_time += (t1 - t0)
            except Exception as e:
                print(f"Error during loss calculation or optimization at epoch {epoch}: {e}")
                continue  # 跳过当前 epoch，继续下一个

        print("优化完成！")
        
        # === 6. 返回最终结果 ===
        if self.residual_mode:
            final_points = (self.init_points_anchor + self.delta_V_prime).detach().cpu().numpy()
        else:
            final_points = self.V_prime.detach().cpu().numpy()
            
        # ... (最终对比图保存部分，和您原来的代码一样) ...
        # 新增：保存 epoch0 与最终 epoch 的对比图
        if bounds_for_vis is not None and output_dir_for_vis is not None:
            try:
                comp_dir = os.path.join(output_dir_for_vis, 'comparisons')
                if not os.path.exists(comp_dir):
                    os.makedirs(comp_dir)
                fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
                lon_bounds, lat_bounds = bounds_for_vis['lon_bounds'], bounds_for_vis['lat_bounds']
                axes[0].scatter(initial_V[:, 0], initial_V[:, 1], s=1, alpha=0.5, c='orange')
                axes[0].set_title('Initial (Epoch 0)')
                axes[0].set_xlim(lon_bounds)
                axes[0].set_ylim(lat_bounds)
                axes[0].set_xlabel('Longitude')
                axes[1].scatter(final_points[:, 0], final_points[:, 1], s=1, alpha=0.5, c='green')
                axes[1].set_title(f'Final (Epoch {epochs-1})')
                axes[1].set_xlabel('Longitude')
                for ax in axes:
                    ax.grid(True, linestyle='--', alpha=0.5)
                plt.suptitle(f'Epoch 0 vs Final Epoch Comparison ({self.model_name})', fontsize=16)
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                comp_path = os.path.join(comp_dir, f"{self.model_name}_epoch0_vs_final.png")
                plt.savefig(comp_path, dpi=300)
                plt.close(fig)
                # 新增：保存最终点云数据到 output_dir_for_vis/pointdata/final_points.npy
                pointdata_dir = os.path.join(output_dir_for_vis, 'pointdata')
                if not os.path.exists(pointdata_dir):
                    os.makedirs(pointdata_dir)
                np.save(os.path.join(pointdata_dir, "final_points.npy"), final_points)
                print(f"已保存最终点云数据到 {os.path.join(pointdata_dir, 'final_points.npy')}")
            except Exception as e:
                print(f"Warning: failed to save epoch comparison plot: {e}")

        return final_points


import torch
import geomloss

class WDistanceRefinerGPU(WDistanceRefiner):
    """
    一个使用 geomloss 库在 GPU 上高效计算 Sinkhorn 散度的 refiner。

    这种方法利用了隐函数微分，避免了在反向传播中展开 Sinkhorn 迭代，
    从而在保持理论上梯度正确性的同时，极大地节省了显存。
    所有的计算都在 GPU 上完成。
    """

    # ======================================================================
    #  Method 1: __init__
    # ======================================================================
    def __init__(self, *args, **kwargs):
        """
        初始化函数，存储 sinkhorn_reg 参数。
        
        Args:
            sinkhorn_reg (float): Sinkhorn 算法的正则化强度 (blur)
        """
        super().__init__(*args, **kwargs)
        # self.sinkhorn_reg = sinkhorn_reg
        # 对于没有生成任何点的边界情况的处理方式
        print(f"WDistanceRefinerGPU has been initialized (Geomloss GPU mode), sinkhorn_reg={self.sinkhorn_reg}, penalty_C={self.penalty_C}")

    # ======================================================================
    #  Method 2: _calculate_losses (Overridden Method)
    # ======================================================================
    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        """
        使用 geomloss 在 GPU 上直接计算 Sinkhorn 散度作为 W 距离的近似。
        
        1.  检查 fake_R_i 是否为空，处理边界情况。
        2.  实例化 geomloss 的 SamplesLoss，配置 Sinkhorn 参数。
        3.  直接在 GPU 上计算两个点云之间的损失。梯度会通过 geomloss 
            内置的隐函数微分引擎正确地反向传播。
        4.  计算并添加惩罚项。
        """
        k_real = real_R_i.shape[0]
        k_fake = fake_R_i.shape[0]

        # --- Step 1: 处理边界情况 ---
        # 如果没有生成任何点，则施加一个大的惩罚。这里不会出现k_real为0的情况，因为选取的knn都是大于0的
        if k_fake == 0:
            return {'w_distance': torch.tensor(self.empty_penalty * k_real, device=self.device, requires_grad=True)}

        # --- Step 2: 配置并计算 Geomloss ---
        
        # 定义 Sinkhorn 损失函数。
        # p=2 表示使用 L2 范数（欧氏距离的平方）作为成本矩阵，这对应于 Wasserstein-2 距离。
        # blur 参数就是 Sinkhorn 正则化项。
        # debias=True 有助于得到更准确的距离估计，推荐开启。
        loss_func = geomloss.SamplesLoss(
            loss="sinkhorn", 
            p=2, 
            blur=self.sinkhorn_reg,
            debias=True,  # 修正由正则化引入的偏差
            backend="tensorized"  # 使用张量化后端以利用 GPU 加速
        )
        
        # geomloss 默认处理均匀分布的点云，所以我们不需要手动创建权重。
        # 它返回一个张量，我们需要取出其中的标量值。
        loss_w = loss_func(real_R_i, fake_R_i)

        # --- Step 3: 应用惩罚项 ---
        # 当生成的点不一致多的时候，施加惩罚。
        # 这个逻辑与父类保持一致。
        penalty = None
        if k_fake > k_real:
            penalty = self.penalty_C * torch.relu(torch.tensor(k_fake - k_real, dtype=torch.float32, device=self.device))
        else:
            penalty = self.penalty_C * torch.relu(torch.tensor(k_real - k_fake, dtype=torch.float32, device=self.device))
        
        return {'w_distance': loss_w + penalty}

class WDistanceRefinerGPUWithTV(WDistanceRefinerGPU):
    """
    只用网格化的策略来计算TV正则化，损失函数只包含W距离加一个正则化项。
    """
    def __init__(self, *args, **kwargs):
        self.Grid_size = kwargs.pop('grid_size', 100)
        self.lambda_tv = kwargs.pop('lambda_tv', 0.1)
        super().__init__(*args, **kwargs)
        print(f"WDistanceRefinerGPUWithTV 已初始化 (仅网格TV正则化), grid_size={self.Grid_size}, lambda_tv={self.lambda_tv}")

    def compute_tv_loss(self, point_cloud):
        """
        离散网格 TV
        """
        coords = point_cloud.detach().cpu().numpy()
        H, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=self.Grid_size)
        d = torch.tensor(H, dtype=torch.float32, device=self.device)
        tv_x = torch.sum(torch.abs(d[:, 1:] - d[:, :-1]))
        tv_y = torch.sum(torch.abs(d[1:, :] - d[:-1, :]))
        return tv_x + tv_y
    
    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        losses = super()._calculate_losses(real_R_i, fake_R_i, query, current_V_prime=current_V_prime, **kwargs)
        losses['tv'] = self.compute_tv_loss(current_V_prime)
        return losses
    
    def _get_loss_weights(self, epoch, phase1_epochs):
        weights = super()._get_loss_weights(epoch, phase1_epochs)
        weights['tv'] = self.lambda_tv
        return weights

class WDistanceRefinerCPUPlan(WDistanceRefiner):
    """
    A refiner that computes the optimal transport plan (matching) on the CPU 
    to simplify the GPU computation graph for backpropagation.

    This approach avoids backpropagating through the iterative Sinkhorn algorithm.
    Instead, it calculates the exact Earth Mover's Distance (EMD) plan on the CPU 
    and uses this fixed plan to compute a simple distance loss on the GPU.
    """

    # ======================================================================
    #  Method 1: __init__ (Optional, but good for clarity)
    # ======================================================================
    def __init__(self, *args, **kwargs):
        # We can remove sinkhorn_reg from kwargs if it exists, as it's not used here.
        kwargs.pop('sinkhorn_reg', None)
        super().__init__(*args, **kwargs)
        # We can just rely on the parent's penalty_C and empty_penalty
        print(f"WDistanceRefinerCPUPlan has been initialized (CPU Matching Plan mode), penalty_C={self.penalty_C}")

    # ======================================================================
    #  Method 2: _calculate_losses (Overridden Method)
    # ======================================================================
    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        """
        Calculates the loss using a CPU-computed optimal transport plan.
        
        1.  The point sets are moved to the CPU.
        2.  The exact optimal transport plan (matching) is calculated using ot.emd2.
        3.  The plan is moved back to the GPU as a fixed tensor.
        4.  The loss is computed on the GPU as the sum of squared distances 
            for the given matching. The gradient only flows through the points, 
            not the matching plan.
        """
        k_real = real_R_i.shape[0]
        k_fake = fake_R_i.shape[0]

        # Special case: If no points are generated in the radius, apply a large penalty.
        if k_fake == 0:
            return {'w_distance': torch.tensor(self.empty_penalty, device=self.device, requires_grad=True)}

        # --- Step 1: Compute Optimal Transport Plan on CPU ---
        
        # Detach tensors from the computation graph and move to CPU as NumPy arrays
        real_R_i_cpu = real_R_i.detach().cpu().numpy()
        fake_R_i_cpu = fake_R_i.detach().cpu().numpy()
        
        # Create uniform weights for the distributions
        weights_real_cpu = np.ones((k_real,)) / k_real
        weights_fake_cpu = np.ones((k_fake,)) / k_fake
        
        # Calculate the cost matrix (squared Euclidean distance) on the CPU
        M_cpu = ot.dist(real_R_i_cpu, fake_R_i_cpu, metric='sqeuclidean')
        
        # Compute the exact transport plan (the "matching") on the CPU
        # ot.emd2 returns the total cost, but we can get the plan from the log
        # For simplicity and directness, let's use ot.emd which returns the plan directly.
        transport_plan_cpu = ot.emd(weights_real_cpu, weights_fake_cpu, M_cpu)

        # --- Step 2: Calculate Loss on GPU using the fixed plan ---
        
        # Move the computed plan to the GPU as a fixed tensor (no gradients)
        transport_plan_gpu = torch.from_numpy(transport_plan_cpu).float().to(self.device)
        
        # Re-calculate the cost matrix on the GPU to ensure gradients flow correctly
        # This is the crucial step for backpropagation
        M_gpu = torch.cdist(real_R_i, fake_R_i, p=2)**2
        
        # Calculate the Wasserstein distance as the dot product of the plan and the cost matrix
        # The gradient will flow through M_gpu back to fake_R_i
        loss_w = torch.sum(transport_plan_gpu * M_gpu)
        
        # --- Step 3: Apply Penalty ---
        # Penalty term: Apply a penalty when too many points are generated.
        # This is the same logic as in the parent class.
        penalty = self.penalty_C * torch.relu(torch.tensor(k_fake - k_real, dtype=torch.float32, device=self.device))
        
        return {'w_distance': loss_w + penalty}




class WDistanceRefinerCPUPlanWithTV(WDistanceRefinerCPUPlan):
    """
    只用网格化的策略来计算TV正则化，损失函数只包含W距离加一个正则化项。
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print(f"WDistanceRefinerCPUPlanWithTV 已初始化 (仅网格TV正则化)")
    
    def compute_tv_loss(self, point_cloud):
        """
        离散网格 TV
        """
        grid_size = 200
        coords = point_cloud.detach().cpu().numpy()
        H, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=grid_size)
        d = torch.tensor(H, dtype=torch.float32, device=self.device)
        tv_x = torch.sum(torch.abs(d[:, 1:] - d[:, :-1]))
        tv_y = torch.sum(torch.abs(d[1:, :] - d[:-1, :]))
        return tv_x + tv_y
    
    def _get_loss_weights(self, epoch, phase1_epochs):
        if epoch < phase1_epochs:
            return {'w_distance': 1.0, 'tv': 10.0}
        return {'w_distance': 1.0, 'tv': 5.0}
    
    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        losses = super()._calculate_losses(real_R_i, fake_R_i, query, current_V_prime=current_V_prime, **kwargs)
        losses['tv'] = self.compute_tv_loss(current_V_prime)
        return losses
# ==============================================================================
# 新增：使用 cvxpy + MOSEK 求解精确 Wasserstein 距离的重建器
# ==============================================================================
import cvxpy as cp
from scipy.spatial.distance import cdist

class ExactWDistanceRefiner(BaseGenerativeRefiner):
    """
    精确版本：对每次查询使用 cvxpy 调用 MOSEK 求解最优运输线性规划，计算真实 W1 距离。
    注意：运行在 CPU 上，适合小规模测试。
    """
    def __init__(self, real_query_results, num_points_to_gen, bounds,
                 device='cpu', init_points=None, residual_mode=False,
                 penalty_C=1.0, norm='L1'):
        super().__init__(real_query_results, num_points_to_gen, bounds,
                         device=device, init_points=init_points, residual_mode=residual_mode)
        self.penalty_C = penalty_C
        self.norm = norm  # 'L1' or 'L2'
        print(f"ExactWDistanceRefiner 已初始化，penalty_C={penalty_C}, norm={norm}")

    def _get_loss_weights(self, epoch, phase1_epochs):
        if epoch == 0:
            print("\n--- [ExactWDistanceRefiner] 运行精确二分图匹配 ---")
        return {'w_distance': 1.0}

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        # 将张量转为 Numpy
        X = real_R_i.detach().cpu().numpy()
        Y = fake_R_i.detach().cpu().numpy()
        n, m = X.shape[0], Y.shape[0]
        # 构建成本矩阵
        p = 1 if self.norm == 'L1' else 2
        C = cdist(X, Y, metric='minkowski', p=p)
        # 构造运输矩阵变量
        Pi = cp.Variable((n, m), nonneg=True)
        # 边际分布，均匀
        mu = np.ones(n) / n
        nu = np.ones(m) / m
        constraints = [cp.sum(Pi, axis=1) == mu,
                       cp.sum(Pi, axis=0) == nu]
        # 目标函数：最小化运输成本
        obj = cp.Minimize(cp.sum(cp.multiply(C, Pi)))
        prob = cp.Problem(obj, constraints)
        # 调用 MOSEK 求解
        prob.solve(solver=cp.MOSEK)
        # 结果
        loss_w = prob.value
        # 多余点惩罚
        extra = max(0, m - n)
        penalty = self.penalty_C * extra
        # 将 CPU 计算的标量转换为 GPU tensor
        loss_val = float(loss_w) + penalty
        # 创建可求导张量以避免 backward 错误（但不会对 V_prime 产生梯度）
        loss_tensor = torch.tensor(loss_val, dtype=torch.float32, device=self.device, requires_grad=True)
        return {'w_distance': loss_tensor}