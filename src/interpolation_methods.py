import numpy as np
from abc import ABC, abstractmethod
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.optim as optim

class InterpolationBase(ABC):
    def __init__(self, matrix):
        self.matrix = matrix
        self.completed_matrix = matrix.copy()

    @abstractmethod
    def interpolate(self):
        """子类需要实现具体的插值逻辑"""
        pass

    def get_completed_matrix(self):
        return self.completed_matrix.copy()

import h3
import numpy as np
import numpy as np
from shapely.geometry import Point, Polygon
class AuxAlignInterpolation(InterpolationBase):
    def __init__(self, aux_data, queries, h3_resolution, rho_max=10):
        """
        初始化 AuxAlign 插值器（真实攻击模式）。

        :param aux_data: 辅助数据集 (DataFrame, $D_B$)。
        :param queries: 查询结果列表。
                        格式: [(lon, lat, radius, L_v_count, L_B_count), ...]
        :param h3_resolution: H3 网格分辨率。
        :param rho_max: ρ 的最大裁剪值。
        """
        self.aux_data = aux_data
        self.queries = queries
        self.h3_resolution = h3_resolution
        self.rho_max = rho_max

        # --- 以下与之前相同 ---

        # 1. 计算我们自己的 H3 密度图 (D_B)
        self.aux_density = self._compute_density(self.aux_data)

        # 2. 定义 H (仅基于我们的辅助数据)
        #    注意：我们不知道受害者的 H3 单元格，所以 H 只能来自 D_B
        self.all_h3_cells = set(self.aux_density.keys()) 

        # 3. 预计算所有 H3 单元格的多边形和面积
        self.h3_polygons = {}
        self.h3_areas = {}
        for h in self.all_h3_cells:
            # h3.cell_to_boundary 返回 (lat, lng)
            boundary_lat_lng = h3.cell_to_boundary(h)
            # 转换为 (lon, lat) 用于 shapely
            boundary_lon_lat = [(lng, lat) for lat, lng in boundary_lat_lng]
            
            poly = Polygon(boundary_lon_lat)
            self.h3_polygons[h] = poly
            self.h3_areas[h] = poly.area
            
        # 4. 伪代码 Line 2: \hat{D}_v(h) <- \mathcal{D}_B(h)
        # 初始化估计分布为先验分布
        self.completed_density = {
            h: self.aux_density.get(h, 0) for h in self.all_h3_cells
        }
        
        self._interpolated = False

    def _compute_density(self, data):
        """计算数据集的 H3 网格密度。"""
        density = {}
        for _, row in data.iterrows():
            h3_index = h3.latlng_to_cell(row['latitude'], row['longitude'], self.h3_resolution)
            density[h3_index] = density.get(h3_index, 0) + 1
        return density

    def interpolate(self):
        """
        执行 AuxAlign 插值，估计目标数据分布。
        (实现 Algorithm \ref{alg:auxalign})
        """
        if self._interpolated:
            return

        # 伪代码 Line 4: Initialize $\beta_h, \nu_h$
        beta = {h: 0.0 for h in self.all_h3_cells}
        nu = {h: 0.0 for h in self.all_h3_cells}

        # --- 伪代码 Lines 6-11: Discrepancy Measurement ---
        
        # 伪代码 Line 6: ForEach $q\in Q$
        # 我们直接遍历包含结果的查询列表
        for (q_lon, q_lat, q_radius, l_v_q, l_b_q) in self.queries:
            
            # 1. 创建查询 $q$ 的 Shapely 形状
            q_point = Point(q_lon, q_lat)
            q_circle = q_point.buffer(q_radius)

            # 2. 获取 L_B(q) 和 L_v(q)
            #    (已作为参数 l_v_q 和 l_b_q 传入，不再需要模拟)

            # 3. 伪代码 Line 3: 检查 $q \in Q'$ (即 L_B(q) > 0)
            if l_b_q == 0:
                continue

            # 4. 伪代码 Line 7: 计算 $\rho_q$
            rho_q = min(l_v_q / l_b_q, self.rho_max)

            # 5. 伪代码 Line 8: ForEach $h \in \mathcal{H}_q$
            for h in self.all_h3_cells:
                h_poly = self.h3_polygons[h]
                
                if not q_circle.intersects(h_poly):
                    continue

                # 6. 伪代码 Line 9: 计算 $\beta_{q,h}$
                intersection_area = q_circle.intersection(h_poly).area
                h_area = self.h3_areas[h]
                if h_area == 0: continue
                
                intersection_ratio = intersection_area / h_area
                d_b_h = self.aux_density.get(h, 0)
                beta_q_h = d_b_h * intersection_ratio

                # 7. 伪代码 Line 10-11: 累加 $\beta_h$ 和 $\nu_h$
                beta[h] += beta_q_h
                nu[h] += beta_q_h * rho_q

        # --- 伪代码 Lines 12-16: Ratio-Based Distribution Alignment ---
        
        # 伪代码 Line 12: ForEach $h\in \mathcal{H}$
        for h in self.all_h3_cells:
            # 伪代码 Line 13: If $\beta_h > 0$
            if beta[h] > 0:
                # 伪代码 Line 14: $\widehat{\mathcal{D}}_v(h)\leftarrow \mathcal{D}_{B}(h)\cdot \frac{\nu_{h}}{\beta_h}$
                d_b_h = self.aux_density.get(h, 0)
                scaling_factor = nu[h] / beta[h]
                self.completed_density[h] = d_b_h * scaling_factor
            # Else: 保留 __init__ 中设置的先验值 $\mathcal{D}_B(h)$
            else:
                self.completed_density[h] = self.aux_density.get(h, 0)

        self._interpolated = True

    def get_completed_density(self):
        """
        获取估计的目标数据分布。
        :return: H3 网格密度字典。
        """
        if not self._interpolated:
            self.interpolate()
        return self.completed_density

    def get_completed_matrix(self):
        # 将 completed_density 转换为矩阵形式返回
        matrix = []
        for h, density in self.completed_density.items():
            lat, lon = h3.cell_to_latlng(h)
            matrix.append([lat, lon, density])
        return np.array(matrix).copy()

class KrigingInterpolation(InterpolationBase):
    def __init__(self, matrix, model='linear', variogram_parameters=None):
        """
        初始化克里金插值器。
        
        参数:
        matrix (np.ndarray): 一个 (N, 3) 的数组，列分别为 [latitude, longitude, value]。
                             未知值的 value 应为 np.nan。
        model (str): variogram 模型 (e.g., 'linear', 'power', 'gaussian').
        variogram_parameters (dict): 模型的参数。
        """
        super().__init__(matrix)
        self.model = model
        self.variogram_parameters = variogram_parameters

    def interpolate(self):
        """
        对稀疏点集数据执行普通克里金插值。
        """
        from pykrige.ok import OrdinaryKriging
        # 1. 分离已知点和未知点
        # np.isnan() 用于安全地检查 NaN 值
        known_mask = ~np.isnan(self.matrix[:, 2])
        unknown_mask = np.isnan(self.matrix[:, 2])

        # 如果没有已知点，无法插值，直接返回原矩阵
        if not np.any(known_mask):
            print("Warning: No known points to interpolate from.")
            return self.completed_matrix
            
        # 如果所有点都已知，也无需插值
        if not np.any(unknown_mask):
            return self.completed_matrix

        known_points = self.matrix[known_mask]
        
        # 2. 准备 pykrige 需要的输入数据
        # pykrige 通常接收 (x, y, z) 格式，这里我们用 (longitude, latitude, value) 对应
        known_lons = known_points[:, 1]  # x-coordinate
        known_lats = known_points[:, 0]  # y-coordinate
        known_values = known_points[:, 2] # z-value

        # 3. 创建并执行 OrdinaryKriging
        OK = OrdinaryKriging(
            known_lons,
            known_lats,
            known_values,
            variogram_model=self.model,
            # variogram_parameters=self.variogram_parameters,
            verbose=False,
            enable_plotting=False
        )

        # 4. 准备需要预测的点的坐标
        unknown_coords = self.matrix[unknown_mask, :2]
        unknown_lons_to_predict = unknown_coords[:, 1]
        unknown_lats_to_predict = unknown_coords[:, 0]
        
        # 执行插值，'points' 样式用于预测指定点的值
        predicted_values, ss = OK.execute('points', unknown_lons_to_predict, unknown_lats_to_predict)

        # 5. 将预测值填充回结果矩阵
        self.completed_matrix[unknown_mask, 2] = predicted_values

        return self.completed_matrix

# class KrigingInterpolation(InterpolationBase):
#     def __init__(self, matrix, model, variogram_parameters):
#         super().__init__(matrix)
#         self.model = model
#         self.variogram_parameters = variogram_parameters

#     def interpolate(self):
#         from pykrige.ok import OrdinaryKriging
#         rows, cols = self.matrix.shape
#         known_points = np.argwhere(self.matrix < 1.0)
#         known_values = self.matrix[known_points[:, 0], known_points[:, 1]]

#         OK = OrdinaryKriging(
#             known_points[:, 0], known_points[:, 1], known_values,
#             variogram_model=self.model,
#             variogram_parameters=self.variogram_parameters,
#             verbose=False,
#             enable_plotting=False
#         )

#         for i in range(rows):
#             for j in range(cols):
#                 if self.matrix[i, j] == 0:
#                     z, ss = OK.execute('points', np.array([i]), np.array([j]))
#                     self.completed_matrix[i, j] = z[0]


# class IDWInterpolation(InterpolationBase):
#     def __init__(self, matrix, power=2):
#         super().__init__(matrix)
#         self.power = power

#     def interpolate(self):
#         rows, cols = self.matrix.shape
#         known_points = np.argwhere(self.matrix < 1.0)
#         known_values = self.matrix[known_points[:, 0], known_points[:, 1]]

#         for i in range(rows):
#             for j in range(cols):
#                 if self.matrix[i, j] == 0:
#                     distances = np.sqrt((known_points[:, 0] - i) ** 2 + (known_points[:, 1] - j) ** 2)
#                     if np.any(distances == 0):
#                         self.completed_matrix[i, j] = known_values[np.argmin(distances)]
#                     else:
#                         weights = 1 / (distances ** self.power)
#                         weights /= weights.sum()
#                         self.completed_matrix[i, j] = np.dot(weights, known_values)


class IDWInterpolation(InterpolationBase):
    def __init__(self, matrix, power=2):
        """
        初始化反距离权重插值器。
        
        参数:
        matrix (np.ndarray): 一个 (N, 3) 的数组，列分别为 [lat, lon, value]。
                             未知值的 value 应为 np.nan。
        power (int): 距离的幂指数，控制着权重随距离的衰减速度。
        """
        super().__init__(matrix)
        self.power = power

    def interpolate(self):
        """
        对稀疏点集数据执行高性能、地理精确的 IDW 插值。
        """
        # 1. 分离已知点和未知点
        unknown_mask = np.isnan(self.matrix[:, 2])
        known_mask = ~unknown_mask

        # 如果没有已知点或所有点都已知，则无需插值
        if not np.any(known_mask) or not np.any(unknown_mask):
            return self.completed_matrix

        known_coords = self.matrix[known_mask, :2]
        known_values = self.matrix[known_mask, 2]
        
        unknown_coords = self.matrix[unknown_mask, :2]
        
        # 2. 计算距离矩阵 (关键步骤)
        # 将经纬度从度转换为弧度，以供 haversine_distances 使用
        known_coords_rad = np.radians(known_coords)
        unknown_coords_rad = np.radians(unknown_coords)

        # 高效计算所有未知点到所有已知点的 Haversine 距离 (单位：米)
        # 结果 distance_matrix 的形状为 (num_unknown, num_known)
        from sklearn.metrics.pairwise import haversine_distances
        distance_matrix = haversine_distances(unknown_coords_rad, known_coords_rad) * 6371000 # 乘以地球半径（米）

        # 3. 处理距离为零的特殊情况
        # 检查每个未知点是否存在一个距离它为零的已知点
        is_zero_dist = np.isclose(distance_matrix, 0)
        
        # 找到每个未知点（每一行）是否有零距离点
        row_has_zero = np.any(is_zero_dist, axis=1)

        # 准备一个数组来存储所有插值结果
        interpolated_values = np.zeros(unknown_coords.shape[0])

        # 对于那些与某个已知点重合的未知点，其值直接等于该已知点的值
        if np.any(row_has_zero):
            # 找到零距离点在 known_values 中的索引
            zero_indices = np.argmax(is_zero_dist[row_has_zero, :], axis=1)
            interpolated_values[row_has_zero] = known_values[zero_indices]

        # 4. 向量化计算非零距离点的权重和插值
        # 只处理那些不与任何已知点重合的未知点
        if not np.all(row_has_zero):
            # 获取需要计算的未知点的距离
            dist_to_calc = distance_matrix[~row_has_zero, :]
            
            # 计算权重: weights = 1 / (distance ^ power)
            weights = 1.0 / np.power(dist_to_calc, self.power)
            
            # 按行归一化权重 (使每行的权重和为1)
            weights /= np.sum(weights, axis=1, keepdims=True)
            
            # 使用矩阵乘法或点积高效计算加权平均值
            # np.sum(weights * known_values, axis=1) 是向量化的加权求和
            weighted_avg = np.sum(weights * known_values, axis=1)
            
            interpolated_values[~row_has_zero] = weighted_avg

        # 5. 将计算出的所有插值填充回结果矩阵
        self.completed_matrix[unknown_mask, 2] = interpolated_values

        return self.completed_matrix


class MSpNMInterpolation(InterpolationBase):
    """
    使用 "Modified Schatten-p Norm Minimization" (MSpNM) 算法进行矩阵补全。
    该实现基于论文中的 ISVTA 算法。
    """
    def __init__(self, matrix, p=0.5, mu=0.9, lambda_reg=0.1, max_iter=200, tol=1e-5, epsilon=1e-6):
        """
        初始化算法参数。

        :param matrix: 带有 np.nan 值的输入矩阵。
        :param p: Schatten-p 范数中的 p 值 (0 < p < 1)。
        :param mu: 步长参数。论文建议 0 < mu < 1/||A||_2^2。对于矩阵补全，||A||_2^2 = 1。
        :param lambda_reg: 正则化参数 λ。
        :param max_iter: 最大迭代次数。
        :param tol: 收敛阈值。
        :param epsilon: 一个小的正数，用于防止除以零。
        """
        super().__init__(matrix)
        
        # 记录已知元素的位置
        self.observed_mask = ~np.isnan(matrix)
        
        # 计算已知元素除以所有已知格子的第三维的平均值，matrix是N*3的，第三维是值
        mean_value = np.nansum(matrix[:, 2]) / np.sum(self.observed_mask[:, 2])

        # 对缺失值进行平均填充作为初始估计 X^0
        self.completed_matrix[~self.observed_mask] = mean_value
        
        # 算法超参数
        if not (0 < p < 1):
            raise ValueError("参数 p 必须在 (0, 1) 范围内。")
        self.p = p
        self.mu = mu
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        self.tol = tol
        self.epsilon = epsilon

    def interpolate(self):
        """
        执行 ISVTA 迭代算法来补全矩阵。
        """
        for k in range(self.max_iter):
            X_k = self.completed_matrix.copy()

            # 对应步骤 1: 更新 B_μ(X^k) 
            # B_μ(X^k) = X^k - μ * A*(A(X^k) - b)
            # 在矩阵补全问题中，A(X) 是在观测位置上的投影 P_Ω(X)
            grad = (X_k - self.matrix)
            grad[~self.observed_mask] = 0  # A*(A(X^k) - b) 等价于 P_Ω(X^k - M)
            B = X_k - self.mu * grad

            # 执行加权奇异值阈值 (WSVT) 操作, 对应公式 (11) 
            # 1. 对 B 进行 SVD 分解
            U, s_B, Vt = np.linalg.svd(B, full_matrices=False)

            # 2. 计算权重 w_i, 对应公式 (4) 
            # 权重 w_i = 1 / (σ_i(X^k) + ε_i)^(1-p)
            # 注意：权重依赖于上一步迭代 X^k 的奇异值
            _, s_X, _ = np.linalg.svd(X_k, full_matrices=False)
            
            # 确保权重向量和奇异值向量 s_B 的长度一致
            num_singular_values = len(s_B)
            s_X_padded = np.zeros(num_singular_values)
            len_s_X = len(s_X)
            if len_s_X > 0:
                s_X_padded[:min(len_s_X, num_singular_values)] = s_X[:num_singular_values]

            weights = 1.0 / (s_X_padded + self.epsilon)**(1 - self.p)

            # 3. 计算阈值并应用
            # S_{τw}(Σ) = Diag{(Σ_{ii} - τw_i)_+} 
            # 其中 τ = λμ 
            tau = self.lambda_reg * self.mu
            thresholds = tau * weights
            s_new = np.maximum(s_B - thresholds, 0)

            # 4. 重构矩阵 X^{k+1}
            self.completed_matrix = U @ np.diag(s_new) @ Vt
            
            # (可选但推荐的步骤) 强制保持观测值不变，确保解与已知数据一致
            # self.completed_matrix[self.observed_mask] = self.matrix[self.observed_mask]

            # 检查收敛性
            diff = np.linalg.norm(self.completed_matrix - X_k, 'fro') / (np.linalg.norm(X_k, 'fro') + self.epsilon)
            if diff < self.tol:
                print(f"在第 {k+1} 次迭代后收敛。")
                break
        
        return self.completed_matrix


class nuclearInterpolation(InterpolationBase):
    def __init__(self, matrix, lambda_reg=0.1):
        super().__init__(matrix)
        self.lambda_reg = lambda_reg

    def nuclear_norm_complete(self, observed_matrix, mask):
        """
        核范数最小化矩阵补全
        参数:
            observed_matrix : 已观测矩阵（缺失位置可填0）
            mask : 观测位置掩码（1表示已观测，0表示缺失）
            lambda_reg : 正则化系数
        """
        m, n = observed_matrix.shape

        def objective(x):
            X = x.reshape(m, n)
            u, s, vh = np.linalg.svd(X, full_matrices=False)
            nuclear_norm = np.sum(s)
            error = np.sum(mask * (X - observed_matrix) ** 2)
            return nuclear_norm + self.lambda_reg * error

        def constraint(x):
            X = x.reshape(m, n)
            return (mask * X - mask * observed_matrix).flatten()

        x0 = observed_matrix.flatten()
        cons = {'type': 'eq', 'fun': constraint}
        result = minimize(objective, x0, constraints=cons)
        return result.x.reshape(m, n)

    def interpolate(self):
        mask = self.matrix < 1.0
        self.completed_matrix = self.nuclear_norm_complete(self.matrix, mask)

class MatrixFactorizationInterpolation(InterpolationBase):
    def __init__(self, matrix):
        super().__init__(matrix)
    
    def interpolate(self):
        from src.InterMethods.MF import MF, find_optimal_k
        np.random.seed(42)
        mask = self.matrix < 1.0
        self.matrix[mask] = np.nan
        best_k = find_optimal_k(
            self.matrix.copy(),
            num_features=4,
            k_range=(1, 150),
            alpha=0.2,
            beta=0.01,
            iterations=20,
            decay_rate=0.92
        )
        mf = MF(self.matrix.copy(), best_k, alpha=0.05, beta=0.01, iterations=200, decay_rate=0.95)
        mf.train()
        X_hat = mf.full_matrix()
        X_comp = mf.replace_nan(X_hat)
        self.completed_matrix = X_comp

class MFlandmarkInterpolation(InterpolationBase):
    def __init__(self, matrix, k=10, alpha=0.001, beta=0.001, lmd=0.1, iterations=500, p=5, cluster=True):
        super().__init__(matrix)
        self.k = k
        self.alpha = alpha
        self.beta = beta
        self.lmd = lmd
        self.iterations = iterations
        self.p = p
        self.cluster = cluster

    def interpolate(self):
        print("Using SMFL for interpolation...")
        from src.InterMethods.imputation_landmark import SMFL
        np.random.seed(42)
         # 进行归一化处理
        smfl = SMFL.SMFL(X=self.matrix, k=self.k, alpha=self.alpha, beta=self.beta, iterations=self.iterations, lmd=self.lmd, cluster=self.cluster, p=self.p)
        print("Starting SMFL training...")
        training_process = smfl.train(method=2)
        X_hat = smfl.full_matrix()
        X_comp = smfl.replace_nan(X_hat)
        self.completed_matrix = X_comp.copy()
        
        print("SMFL interpolation completed.")

class SVDInterpolation(InterpolationBase):
    def __init__(self, matrix, EPOCHS=1000, LEARNING_RATE=0.001):
        super().__init__(matrix)
        self.EPOCHS = EPOCHS
        self.LEARNING_RATE = LEARNING_RATE
    
    def interpolate(self):
        from src.InterMethods.SVDPP import SVDPP
        USERS = self.matrix.shape[0]
        ITEMS = self.matrix.shape[1]
        
        EPOCHS = self.EPOCHS
        LEARNING_RATE = self.LEARNING_RATE

        # 构建训练集
        train_data = []
        for u in range(USERS):
            for i in range(ITEMS):
                if self.matrix[u, i] >= 0.1:
                    train_data.append((u+1, i+1, self.matrix[u, i]))

        svdpp = SVDPP(epoch=EPOCHS, eta=LEARNING_RATE, userNums=USERS, itemNums=ITEMS, f=30)
        svdpp.fit(train_data)

         # 构建测试集
        test_positions = []
        test_values = []
        test_set = []
        for u in range(USERS):
            for i in range(ITEMS):
                test_positions.append([u+1, i+1])
                test_values.append(self.matrix[u, i])
                test_set.append((u+1, i+1, self.matrix[u, i]))
        
        predictions, rmse = svdpp.evaluate(test_set)
        completed_matrix = np.zeros((USERS, ITEMS))
        for (u, i), pred in zip(test_positions, predictions):
            completed_matrix[u-1, i-1] = pred
        
        self.completed_matrix = completed_matrix
    

class SpaFormerInterpolation(InterpolationBase):
    def __init__(self, matrix, device='cuda' if torch.cuda.is_available() else 'cpu', num_layers=3, num_iterations=3000, lr=0.005, mask_ratio=0.25, d_model=16, num_heads=2, d_ff=32):
        """
        Initializes the SpaFormer interpolation method.
        
        Args:
            matrix (np.ndarray): The input data matrix with shape (num_points, 3),
                                 where columns are [longitude, latitude, value].
                                 Missing values should be represented as np.nan.
            device (str): The device to run the model on ('cuda' or 'cpu').
        """
        super().__init__(matrix)
        self.device = device
        self.num_layers = num_layers
        self.num_iterations = num_iterations
        self.lr = lr
        self.mask_ratio = mask_ratio
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        print(f"SpaFormer will run on device: {self.device}")

        # As per your instruction, we assume these are available from the specified path.
        # Note: The `train_and_predict_on_single_sample` function should be modified
        # to accept a 'device' argument to ensure tensors are moved correctly.
        from src.InterMethods.SpaFormer.spaFormer import SpaFormer, SpaFormerDataProcessor, train_and_predict_on_single_sample
        self.SpaFormer = SpaFormer
        self.SpaFormerDataProcessor = SpaFormerDataProcessor
        self.train_and_predict_on_single_sample = train_and_predict_on_single_sample
    
    def interpolate(self):
        """
        Performs spatial interpolation using the SpaFormer model with a
        "train-at-test-time" self-supervised strategy on the input matrix.

        Args:
            num_iterations (int): The number of training iterations on the single sample.
            lr (float): The learning rate for the Adam optimizer.
            mask_ratio (float): The proportion of known points to dynamically mask during each training iteration.
            d_model (int): The embedding dimension of the SpaFormer model.
            num_heads (int): The number of attention heads in the SpaFormer model.

        Returns:
            np.ndarray: A new matrix with the same shape as the input,
                        where NaN values have been replaced by the model's predictions.
        """
        print("Initializing SpaFormer interpolation process...")

        # 1. Instantiate the data processor using the coordinates from the input matrix.
        # This calculates and stores the global relative position information.
        processor = self.SpaFormerDataProcessor(node_coords=self.matrix[:, :2])
        
        # 2. Instantiate the SpaFormer model with the specified hyperparameters.
        # The model is immediately moved to the designated device.
        model = self.SpaFormer(
            num_nodes=self.matrix.shape[0],
            num_layers=self.num_layers,      # Following the paper's findings
            d_model=self.d_model,
            num_heads=self.num_heads,
            d_ff=self.d_ff           # Following the paper's findings
        ).to(self.device)

        # 3. Call the main function to perform self-supervised training and prediction.
        # This function encapsulates the entire complex logic of dynamically masking,
        # training the model on the known parts of the data, and then predicting the unknowns.
        print(f"Starting self-supervised training for {self.num_iterations} iterations...")

        tensor_matrix = torch.tensor(self.matrix).cuda()
        completed_values = self.train_and_predict_on_single_sample(
            model=model,
            processor=processor,
            data=tensor_matrix,
            num_iterations=self.num_iterations,
            lr=self.lr,
            mask_ratio=self.mask_ratio,
        )

        completed_values = completed_values.cpu().numpy()
        # 4. Construct the final, fully interpolated output matrix.
        result_matrix = self.matrix.copy()
        result_matrix[:, 2] = completed_values

        self.completed_matrix = result_matrix.copy()
        # 如果有负值，替换为平均值
        negative_mask = result_matrix[:, 2] < 0
        if np.any(negative_mask):
            mean_value = np.mean(result_matrix[~negative_mask, 2])
            result_matrix[negative_mask, 2] = mean_value
            print(f"Negative values found and replaced with mean value: {mean_value}")
        print("SpaFormer interpolation process finished successfully.")
        return result_matrix

class DoNothingInterpolation(InterpolationBase):
    def __init__(self, matrix):
        super().__init__(matrix)

    def interpolate(self):
        print("No interpolation performed. Returning the original matrix.")
        # 把np.nan替换为0

        self.completed_matrix = self.matrix.copy()
        self.completed_matrix[np.isnan(self.completed_matrix)] = 0


class OURSInterpolation(InterpolationBase):
    def __init__(self, matrix, npy_base_road="./baselines/OURS/data/", h3_resolution=7, ratio=0.1, query_mode='random', epsilon=-1):
        super().__init__(matrix=matrix)
        self.query_ratio = ratio
        self.query_mode = query_mode
        if epsilon > 0:
            self.npy_road =  npy_base_road + f"{self.query_ratio}_{self.query_mode}_eps{epsilon}.npy"
        else:
            self.npy_road =  npy_base_road + f"{self.query_ratio}_{self.query_mode}.npy"
        print(f"Loading point cloud data from: {self.npy_road}")
        self.h3_resolution = h3_resolution
        import os
        if not os.path.exists(self.npy_road):
            raise ValueError(f"Specified npy_base_road does not exist: {self.npy_road}")

    def interpolate(self):
        """
        加载点坐标数据，统计落入每个 H3 单元格的点数，并格式化为标准矩阵。
        
        返回:
        np.ndarray: 一个 (N, 3) 的矩阵，其中 N 是结果中非零 H3 单元格的数量。
                    列为 [h3_centroid_lat, h3_centroid_lon, point_count]。
        """
        import h3
        # 第一步：读入指定路径的点云 npy 数据
        print(f"Loading point coordinate data from: {self.npy_road}")
        point_cloud = np.load(self.npy_road)
        
        # 【修改】验证文件现在是 (M, 2) 的形状
        if point_cloud.ndim != 2 or point_cloud.shape[1] != 2:
            raise ValueError("The .npy file must be a 2D array with 2 columns [lon, lat].")

        # 第二步：将点聚合到 H3 网格上（现在是计数逻辑）
        h3_counts = {}
        # 现在我们遍历 (lon, lat) 对
        for lon, lat in point_cloud:
            h3_index = h3.latlng_to_cell(lat, lon, self.h3_resolution)
            # 【修改】对每个 H3 单元格的计数加 1
            h3_counts[h3_index] = h3_counts.get(h3_index, 0) + 1

        # 第三步：将聚合后的 H3 字典转换为 (N, 3) 的矩阵 (这部分逻辑不变)
        result_list = []
        for h3_index, count in h3_counts.items():
            lat, lon = h3.cell_to_latlng(h3_index)
            # 最后一列现在是点的数量 (count)
            result_list.append([lat, lon, count])
            
        if not result_list:
            print("Warning: The loaded point cloud resulted in an empty H3 grid.")
            self.completed_matrix = np.empty((0, 3))
        else:
            self.completed_matrix = np.array(result_list)
        
        print(f"Counting complete. Generated a matrix with shape: {self.completed_matrix.shape}")



class MLPInterpolation(InterpolationBase):
    def __init__(self, matrix, hidden_layers=[], device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__(matrix)
        self.hidden_layers = hidden_layers
        self.device = device

        from src.InterMethods.MLP import MatrixCompletionMLP
        self.model = MatrixCompletionMLP(hidden_layers=hidden_layers).to(self.device)

    def train_mlp(self, model, criterion, optimizer, data_loader, num_epochs):
        model.train()
        for epoch in range(num_epochs):
            for inputs, targets in data_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
    
    def predict_missing_values(self, model):
        model.eval()
        with torch.no_grad():
            for i in range(self.matrix.shape[0]):
                for j in range(self.matrix.shape[1]):
                    input_tensor = torch.tensor([i, j], dtype=torch.float32).unsqueeze(0).to(self.device)
                    prediction = model(input_tensor).cpu().item()
                    if prediction < 0:
                        prediction = 0
                    self.completed_matrix[i][j] = prediction

    def interpolate(self):
        data = []
        for i in range(self.matrix.shape[0]):
            for j in range(self.matrix.shape[1]):
                if self.matrix[i][j] != 0:
                    data.append([i, j, self.matrix[i][j], self.matrix[i][j]])
        data = np.array(data)
        inputs = data[:, :2]
        targets = data[:, 2]

        inputs = torch.tensor(inputs, dtype=torch.float32)
        targets = torch.tensor(targets, dtype=torch.float32)

        dataset = torch.utils.data.TensorDataset(inputs, targets)
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-5)

        self.train_mlp(self.model, criterion, optimizer, data_loader, num_epochs=500)
        self.predict_missing_values(self.model)

class ENCODEMLPMatrixCompletion(MLPInterpolation):
    def __init__(self, matrix, hidden_layers=[], encoding_method='z_curve', device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__(matrix)
        self.hidden_layers = hidden_layers
        self.device = device
        self.encoding_method = encoding_method

        from src.InterMethods.MLP import  MatrixCompletion_ENCODE_MLP
        self.model = MatrixCompletion_ENCODE_MLP(hidden_layers=hidden_layers).to(self.device)

    def get_z_curve_index(self, x, y):
        # Convert x and y to binary strings
        x_bin = format(x, '016b')
        y_bin = format(y, '016b')
        # Interleave bits
        z_curve = ''.join(''.join(t) for t in zip(x_bin, y_bin))
        return int(z_curve, 2)

    def get_hilbert_index(self, x, y, n):
        d = 0
        rv = 0
        for s in range(n.bit_length() - 1, -1, -1):
            rx = (x >> s) & 1
            ry = (y >> s) & 1
            r = (rx << 1) + ry
            rv = (rv << 2) + ((r + d) & 3)
            d = ((d + (r ^ 3)) & 3)
        return rv
    
    def interpolate(self):
        data = []
        for i in range(self.matrix.shape[0]):
            for j in range(self.matrix.shape[1]):
                if self.matrix[i][j] != 0:
                    if self.encoding_method == 'z_curve':
                        index = self.get_z_curve_index(i, j)
                    elif self.encoding_method == 'hilbert_curve':
                        index = self.get_hilbert_index(i, j, self.matrix.shape[0])
                    else:
                        raise ValueError("Unsupported encoding method")
                    data.append([i, j, index, self.matrix[i][j]])
        
        data = np.array(data)
        inputs = data[:, :3]
        targets = data[:, 3]
        inputs = torch.tensor(inputs, dtype=torch.float32).to(self.device)
        targets = torch.tensor(targets, dtype=torch.float32).to(self.device)
        dataset = torch.utils.data.TensorDataset(inputs, targets)
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-5)
        self.train_mlp(self.model, criterion, optimizer, data_loader, num_epochs=500)
        self.predict_missing_values(self.model)
        
    def predict_missing_values(self, model):
        self.model.eval()
        with torch.no_grad():
            for i in range(self.matrix.shape[0]):
                for j in range(self.matrix.shape[1]):
                    if self.encoding_method == 'z_curve':
                        index = self.get_z_curve_index(i, j)
                    elif self.encoding_method == 'hilbert_curve':
                        index = self.get_hilbert_index(i, j, self.matrix.shape[0])
                    else:
                        raise ValueError("Unsupported encoding method")
                    input_tensor = torch.tensor([i, j, index], dtype=torch.float32).unsqueeze(0).to(self.device)
                    prediction = model(input_tensor).cpu().item()
                    if prediction < 0:
                        prediction = 0
                    self.completed_matrix[i][j] = prediction


# 实现带掩码的自编码器的方式
class MaskAutoEncoderMatrixCompletion(InterpolationBase):
    def __init__(self, matrix, indexWay='hilbert'):
        super().__init__(matrix)
        from src.InterMethods.MaskEncode import IndexAutoencoder
        self.model = IndexAutoencoder(input_rows=matrix.shape[0], input_cols=matrix.shape[1])
        self.indexWay = indexWay
    
    def interpolate(self):
        self.model.My_train(self.matrix.copy(), indexWay=self.indexWay, num_epochs=200, mask_ratio=0.15, batch_size=1, device='cuda')
        self.completed_matrix = self.model.predict_missing_values(knn_points_grid=self.matrix, indexWay=self.indexWay)
