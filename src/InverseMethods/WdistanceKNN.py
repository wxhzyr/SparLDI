import torch
import ot
from time import time
import os
import numpy as np
from tqdm import tqdm
# 假设其他依赖项已导入，如 save_refinement_snapshot, plt 等
import matplotlib.pyplot as plt
import torch.nn as nn
from .GenerativeRefiner import BaseGenerativeRefiner, save_refinement_snapshot
import torch
import geomloss

# ======================================================================
#   方案 1: WDistanceRefinerKNN (新基类 - 基于精确的KNN查询)
# ======================================================================
class WDistanceRefinerKNN(BaseGenerativeRefiner):
    """
    【新基类】使用精确的 K-Nearest-Neighbors 查询进行优化的 Refiner。
    - 这是逻辑上的“标准”实现，保证每个查询都找到 K 个最近点。
    - 循环内逐个计算KNN，计算开销可能较大。
    """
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
        self.sinkhorn_loss = geomloss.SamplesLoss("sinkhorn", p=2, blur=sinkhorn_reg, backend='tensorized')
        print(f"WDistanceRefinerKNN 已初始化 (精确KNN模式)，sinkhorn_reg={sinkhorn_reg}, penalty_C={penalty_C}")

    def _get_loss_weights(self, epoch, phase1_epochs):
        # 此方法在不同版本中保持一致
        if epoch == 0:
            print("\n--- [WDistanceRefiner] 使用精确KNN的Wasserstein距离 ---")
        return {'w_distance': 1.0}

    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        # 此损失计算逻辑在两个版本中完全一致，因此可以被子类继承
        k_real = real_R_i.shape[0]
        k_fake = fake_R_i.shape[0]

        if k_fake == 0:
            return {'w_distance': torch.tensor(self.empty_penalty, device=self.device, requires_grad=True)}
        
        loss_w = self.sinkhorn_loss(real_R_i, fake_R_i)
        
        # 精确KNN模式下 k_fake 总是等于 k_real，所以这个惩罚项理论上不会被触发
        penalty = self.penalty_C * torch.relu(torch.tensor(k_fake - k_real, dtype=torch.float32, device=self.device))
        
        return {'w_distance': loss_w + penalty}

    def refine(self, learning_rate=0.005, epochs=200, phase1_epochs=100, print_every=100,
             # 【新增】增加 batch_size 参数，用于控制多少个样本更新一次梯度
             ground_truth_points_for_vis=None, bounds_for_vis=None, output_dir_for_vis=None, batch_size=32,
             **kwargs):
        """
        【合并反向传播版】
        在一个批次内逐个计算损失，但只在批次结束后进行一次统一的梯度更新。
        """
        if self.residual_mode:
            params_to_optimize = [self.delta_V_prime]
        else:
            params_to_optimize = [self.V_prime]
        
        optimizer = torch.optim.AdamW(params_to_optimize, lr=learning_rate, weight_decay=1e-4 if self.residual_mode else 0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.5)

        print(f"开始在GPU上使用 '{self.model_name}' 模型进行【合并反向传播】优化 (batch_size={batch_size})...")
        
        initial_V = (self.init_points_anchor if self.residual_mode else self.V_prime).clone().detach().cpu().numpy()
        num_queries = len(self.target_queries_list)

        batch_loss_for_output = 0.0

        for epoch in tqdm(range(epochs), desc=f"Refining ({self.model_name})"):
            current_V_prime = None
            if (epoch % print_every == 0) or (epoch == epochs - 1):
                print(f"\nEpoch {epoch}/{epochs}, LR: {scheduler.get_last_lr()[0]:.6f}, Loss: {batch_loss_for_output:.6f}")
                if all([ground_truth_points_for_vis is not None, bounds_for_vis is not None, output_dir_for_vis is not None]):
                    if self.residual_mode:
                        current_V_prime = self.init_points_anchor + self.delta_V_prime
                    else:
                        current_V_prime = self.V_prime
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
            
            # 【新增】外层循环，按 batch_size 步长遍历所有查询
            for i in range(0, num_queries, batch_size):
                if self.residual_mode:
                    current_V_prime = self.init_points_anchor + self.delta_V_prime
                else:
                    current_V_prime = self.V_prime

                # 1. 【打包】准备批次数据
                batch_indices = range(i, min(i + batch_size, num_queries))
                if not batch_indices: continue
                
                real_R_list_batch = [self.target_results_R_list[idx] for idx in batch_indices]
                
                # 过滤掉没有真实结果的查询 (k_real=0)
                valid_mask = [r.shape[0] > 0 for r in real_R_list_batch]
                if not any(valid_mask): continue
                
                queries_batch_list = [self.target_queries_list[idx] for j, idx in enumerate(batch_indices) if valid_mask[j]]
                real_R_list_batch = [r for r in real_R_list_batch if r.shape[0] > 0]
                
                batch_queries = torch.stack(queries_batch_list)
                current_batch_size = batch_queries.shape[0]

                # 2. 【填充】处理可变k值，获取真实点云和权重
                t0 = time()
                k_reals = torch.tensor([r.shape[0] for r in real_R_list_batch], device=self.device)
                max_k = k_reals.max().item()

                # 使用 pad_sequence 高效地将 real_R 列表填充成一个张量
                padded_real_R = nn.utils.rnn.pad_sequence(real_R_list_batch, batch_first=True, padding_value=0.0)
                
                # 创建权重（掩码），用于在计算损失时忽略填充部分
                # 形状: (B, max_k)
                weights_mask = torch.arange(max_k, device=self.device)[None, :] < k_reals[:, None]
                # 归一化权重，使每个样本的权重和为1
                real_weights = weights_mask.float()
                real_weights = real_weights / real_weights.sum(dim=1, keepdim=True)
                
                # 3. 【并行KNN】一次性计算所有距离并找到 top-k
                # 距离矩阵形状: (B, N)
                dists_matrix = torch.cdist(batch_queries, current_V_prime)
                
                # 并行查找 top-k，索引矩阵形状: (B, max_k)
                _, top_k_indices = torch.topk(dists_matrix, k=max_k, largest=False, dim=1)
                
                # 4. 【并行收集】使用高级索引一次性获取所有生成的最近邻点
                # fake_R_batch 形状: (B, max_k, D)
                fake_R_batch = current_V_prime[top_k_indices]
                
                # 5. 【并行计算损失】
                # 注意：geomloss的'sinkhorn'损失函数签名是 loss(alpha, x, beta, y)
                # alpha 和 beta 分别是 x 和 y 的权重
                losses_w_batch = self.sinkhorn_loss(
                    real_weights, padded_real_R,  # 真实点云及其权重
                    real_weights, fake_R_batch    # 生成点云也使用相同权重，以精确匹配 k_real
                )
                
                # 在精确KNN模式下，我们强制生成点云的数量与真实点云匹配，所以惩罚项为0
                # total_batch_loss = losses_w_batch.mean() + penalty
                total_batch_loss = losses_w_batch.mean()
                self.loss_function_time += (time() - t0)
                
                batch_loss_for_output = total_batch_loss.item()
                
                # 6. 【梯度更新】
                if total_batch_loss > 0:
                    t0 = time()
                    optimizer.zero_grad()
                    total_batch_loss.backward()
                    optimizer.step()
                    self.loss_backward_time += (time() - t0)

            scheduler.step()
            #     if self.residual_mode:
            #         current_V_prime = self.init_points_anchor + self.delta_V_prime
            #     else:
            #         current_V_prime = self.V_prime

            #     # 【修改】梯度清零从循环内移动到批次的开始
            #     optimizer.zero_grad()
                
            #     t0 = time()
            #     total_batch_loss = 0
                
            #     # 【新增】确定当前批次处理的样本索引范围
            #     batch_indices = range(i, min(i + batch_size, num_queries))
                
            #     # === 核心逻辑不变：依然是逐个查询计算损失 ===
            #     for original_idx in batch_indices:
            #         query = self.target_queries_list[original_idx]
            #         real_R_i = self.target_results_R_list[original_idx]
            #         k_real = real_R_i.shape[0]

            #         if k_real == 0:
            #             continue

            #         # 1. 计算当前查询到所有生成点的距离
            #         dists = torch.cdist(query.unsqueeze(0), current_V_prime).squeeze(0)
                    
            #         # 2. 找到距离最近的 K 个点的索引
            #         _, top_k_indices = torch.topk(dists, k=k_real, largest=False)
                    
            #         # 3. 选出这 K 个点作为 fake_R_i
            #         fake_R_i = current_V_prime[top_k_indices]
                    
            #         # 4. 调用通用的损失函数进行计算
            #         try:
            #             losses_dict = self._calculate_losses(
            #                 real_R_i=real_R_i, 
            #                 fake_R_i=fake_R_i, 
            #                 query=query, 
            #                 current_V_prime=current_V_prime, 
            #                 **kwargs
            #             )
            #             # 【修改】将单个损失累加到批次总损失中
            #             # 为了保证梯度大小的稳定性，我们将损失除以批次大小
            #             total_batch_loss += losses_dict['w_distance'] / len(batch_indices)
            #         except Exception as e:
            #             print(f"Warning: 计算损失时出错，跳过该查询。错误信息: {e}")
            #             continue
                
            #     t1 = time()
            #     self.loss_function_time += (t1 - t0)
            #     batch_loss_for_output = total_batch_loss.item()
            #     # print(f"  Batch {i//batch_size + 1}/{(num_queries + batch_size - 1)//batch_size}, Batch Loss: {batch_loss_for_output:.6f}, Time: {t1 - t0:.2f}s")
            #     # 【修改】在整个批次计算完成后，才执行一次反向传播和优化器步骤
            #     if total_batch_loss != 0 and torch.is_tensor(total_batch_loss):
            #         t0 = time()
            #         total_batch_loss.backward()
            #         optimizer.step()
            #         t1 = time()
            #         self.loss_backward_time += (t1 - t0)

            # # 【修改】学习率调度器在每个 epoch 结束后执行
            # scheduler.step()

        print("优化完成！")
        
        final_points = None
        
        if self.residual_mode:
            final_points = (self.init_points_anchor + self.delta_V_prime).detach().cpu().numpy()
        else:
            final_points = self.V_prime.detach().cpu().numpy()
        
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
                plt.tight_layout(rect=(0, 0.03, 1, 0.95))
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

class WDistanceRefinerKNNExtended(WDistanceRefinerKNN):
    """
    【扩展版】继承自 WDistanceRefinerKNN。
    - 在 Wasserstein 距离的基础上，增加了一个“径向调节损失”。
    - 该损失旨在影响查询区域周围的点，解决原始模型更新的局部性问题。
    - 通过比较真实半径(r1)和虚假半径(r2)，对两者环形区域内的点施加“扩张”或“收缩”的力，
      使其到查询中心的距离趋向于 r1。
    """
    
    # ======================================================================
    #   方法 1: __init__ (重写)
    # ======================================================================
    def __init__(self, *args, **kwargs):
        # 修改成从kwargs弹出的方式
        self.lambda_reg = kwargs.pop('influence_reg', 0.1)
        self.influence_factor = kwargs.pop('influence_factor', 1.0) # 理论上可以放大或缩小影响范围，默认为1
        super().__init__(*args, **kwargs)
        print(f"WDistanceRefinerKNNExtended 已初始化 (精确KNN+径向调节), influence_reg={self.lambda_reg}")

    # ======================================================================
    #   方法 2: _get_loss_weights (重写)
    # ======================================================================
    def _get_loss_weights(self, epoch, phase1_epochs):
        # 继承父类的权重设置
        weights = super()._get_loss_weights(epoch, phase1_epochs)
        # 增加新损失项的权重
        weights['radial_reg'] = self.lambda_reg
        if epoch == 0:
            print("\n--- [WDistanceRefiner] 使用精确KNN + 径向调节损失 ---")
        return weights

    # ======================================================================
    #   方法 3: _calculate_losses (重写)
    # ======================================================================
    def _calculate_losses(self, real_R_i, fake_R_i, query, current_V_prime, **kwargs):
        """
        在父类计算的 W 距离损失基础上，增加径向调节损失。
        """
        # --- 1. 首先，调用父类的方法计算基础的 Wasserstein 距离损失 ---
        losses = super()._calculate_losses(real_R_i, fake_R_i, query, current_V_prime, **kwargs)
        
        # --- 2. 接着，计算新的径向调节损失 ---
        k_real = real_R_i.shape[0]
        k_fake = fake_R_i.shape[0]

        # 如果真实或虚假结果为空，则无法计算半径，不添加此项损失
        if k_real == 0 or k_fake == 0:
            losses['radial_reg'] = torch.tensor(0.0, device=self.device)
            return losses

        # a. 计算真实半径 r1 和虚假半径 r2（保持Tensor类型，不用.item()）
        r1 = torch.max(torch.cdist(query.unsqueeze(0), real_R_i))
        if r1.dim() > 0:
            r1 = r1.view(-1)[0]
        r2 = torch.max(torch.cdist(query.unsqueeze(0), fake_R_i))
        if r2.dim() > 0:
            r2 = r2.view(-1)[0]
        # 确保 self.influence_factor 是 float 类型，否则 torch.tensor(str, ...) 会报错
        influence_factor = float(self.influence_factor)
        target_radius = r1 * torch.tensor(influence_factor, device=self.device)

        # b. 定义影响区的内外边界
        inner_radius = torch.min(target_radius, r2)
        outer_radius = torch.max(target_radius, r2)

        # c. 找出所有落入影响区的点
        all_dists = torch.cdist(query.unsqueeze(0), current_V_prime).squeeze(0)
        influence_mask = (all_dists > inner_radius) & (all_dists < outer_radius)
        
        points_in_influence_zone = current_V_prime[influence_mask]
        
        if points_in_influence_zone.shape[0] == 0:
            # 如果影响区内没有点，则正则化损失为0
            losses['radial_reg'] = torch.tensor(0.0, device=self.device)
            return losses

        # d. 计算这些点到查询中心的距离
        dists_in_zone = all_dists[influence_mask]
        
        # e. 计算L2损失：(target_radius - dists_in_zone)^2，并求均值
        radial_loss = torch.mean((target_radius - dists_in_zone)**2)
        
        losses['radial_reg'] = radial_loss
        
        return losses

    def refine(self, learning_rate=0.005, epochs=200, phase1_epochs=100, print_every=100,
         ground_truth_points_for_vis=None, bounds_for_vis=None, output_dir_for_vis=None, batch_size=32,
         **kwargs):
        """
        此方法无需重写，直接继承并使用父类的 refine 循环即可。
        父类的 refine 方法在循环中会调用被我们重写了的 _calculate_losses 方法，
        从而自动地将新的损失项纳入总损失中进行反向传播。
        
        为了清晰，我们可以在这里显式调用父类方法。
        """
        return super().refine(learning_rate=learning_rate, epochs=epochs, phase1_epochs=phase1_epochs, print_every=print_every,
                              ground_truth_points_for_vis=ground_truth_points_for_vis, bounds_for_vis=bounds_for_vis, output_dir_for_vis=output_dir_for_vis,
                              batch_size=batch_size, **kwargs)

