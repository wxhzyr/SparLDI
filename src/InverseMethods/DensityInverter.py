import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from shapely.geometry import Point, Polygon, box
from tqdm import tqdm # 用于显示进度条，处理大规模数据时很有用

import numpy as np
from scipy.sparse import lil_matrix
from tqdm import tqdm # 推荐使用，可以直观地看到计算进度
# 确保其他导入也在文件顶部


class DensityInverter:
    """
    通过 kNN 查询结果反演数据点空间密度分布。

    该类实现了基于加权最小二乘和总变分正则化的密度反演算法。
    """
    def __init__(self, query_results, lat_bounds, lon_bounds, grid_shape=(100, 100)):
        """
        初始化密度反演器。

        参数:
        - query_results (list): kNN 查询结果列表。
            每个元素是一个元组 (query_point, result_points)，例如:
            [(q_i, [p_1, p_2, ..., p_k]), ...]
            其中 q_i 是一个 (经度, 纬度) 元组，result_points 是 k 个点的列表。
        - lat_bounds (tuple): 纬度的上下限 (min_lat, max_lat)。
        - lon_bounds (tuple): 经度的上下限 (min_lon, max_lon)。
        - grid_shape (tuple): 网格的形状 (n_rows, n_cols)，对应 (纬度方向格数, 经度方向格数)。
        """
        self.query_results = query_results
        self.lat_bounds = lat_bounds
        self.lon_bounds = lon_bounds
        self.grid_shape = grid_shape
        self.n_rows, self.n_cols = grid_shape
        self.M = len(query_results) # 查询总数 M
        # self.k = len(query_results[0][1]) if self.M > 0 else 0 # k值

        # 待计算的属性
        self.grid_polygons = None # 每个网格的 Shapely Polygon 对象
        self.query_circles = None # 每个查询的 Shapely Point 对象（用于计算距离和定义圆）
        self.weights_matrix = None # 权重矩阵 W (M x N), N = n_rows * n_cols
        self.density_map = None # 求解出的密度分布图 n_uv

        # print(f"初始化完成: {self.M} 次查询, k={self.k}, 网格形状={self.grid_shape}")

    def _prepare_grid(self):
        """
        根据经纬度范围和网格形状，创建网格并保存为 Shapely Polygon 对象。
        """
        print("步骤 1: 正在准备地理网格...")
        
        # 创建一个空的 numpy 数组，用于存放 shapely 对象
        self.grid_polygons = np.empty(self.grid_shape, dtype=object)

        # 使用 np.linspace 创建网格的边界线
        # 注意：经度(lon)对应x轴(列), 纬度(lat)对应y轴(行)
        lon_edges = np.linspace(self.lon_bounds[0], self.lon_bounds[1], self.n_cols + 1)
        lat_edges = np.linspace(self.lat_bounds[0], self.lat_bounds[1], self.n_rows + 1)

        # 计算单个网格的尺寸（以度为单位）
        self.cell_height = lat_edges[1] - lat_edges[0]
        self.cell_width = lon_edges[1] - lon_edges[0]
        
        # 这是以“平方度”为单位的面积，对于计算面积比例是足够的。
        # 注意：在真实的地理应用中，若要计算精确的平方米面积，需要进行地图投影。
        self.cell_area = self.cell_height * self.cell_width
        if self.cell_area == 0:
            raise ValueError("网格单元面积为零，请检查经纬度范围和网格形状。")

        # 遍历并创建每个网格的 Polygon 对象
        # i 对应行 (纬度), j 对应列 (经度)
        for i in range(self.n_rows):
            for j in range(self.n_cols):
                # shapely.geometry.box(minx, miny, maxx, maxy)
                # minx -> lon_edges[j], miny -> lat_edges[i]
                # maxx -> lon_edges[j+1], maxy -> lat_edges[i+1]
                self.grid_polygons[i, j] = box(lon_edges[j], lat_edges[i], lon_edges[j+1], lat_edges[i+1])

        print(f"地理网格准备完毕。")
        print(f" -> 网格尺寸: {self.n_rows} 行 x {self.n_cols} 列")
        print(f" -> 单个网格大小(度): {self.cell_width:.6f} (经度) x {self.cell_height:.6f} (纬度)")


    def _prepare_query_circles(self):
        """
        从查询结果中计算每个查询圆的圆心和半径。
        圆心是查询点，半径是查询点到其k个结果中最远点的距离。
        """
        print("步骤 2: 正在计算查询圆...")
        if self.M == 0:
            print(" -> 无查询数据，跳过此步骤。")
            self.query_circles_info = []
            return

        self.query_circles_info = []
        
        # 遍历所有查询结果
        for query_point_coords, result_points_coords in self.query_results:
            # 将坐标转换为 numpy 数组以便进行向量化计算
            q_point_np = np.array(query_point_coords)
            r_points_np = np.array(result_points_coords)
            
            # 高效计算查询点到所有结果点的欧几里得距离
            distances = np.linalg.norm(r_points_np - q_point_np, axis=1)
            
            # 半径是到最远邻居的距离
            radius = np.max(distances)
            
            # 存储圆心（作为Shapely对象）和计算出的半径
            self.query_circles_info.append({
                'center': Point(query_point_coords),
                'radius': radius
            })

        # 打印一些统计信息作为反馈
        avg_radius = np.mean([info['radius'] for info in self.query_circles_info])
        print("查询圆计算完毕。")
        print(f" -> 共处理 {len(self.query_circles_info)} 个查询圆。")
        print(f" -> 平均半径: {avg_radius:.6f} (以经纬度为单位)。")

    # ... (保留其他方法的定义) ...


    def _calculate_weights_matrix(self):
        """
        计算权重矩阵 W，其中 W_ij 是第 i 个查询圆与第 j 个网格的重叠面积比例。
        这是计算最密集的部分，我们使用 Bounding Box 优化来加速。
        """
        print("步骤 3: 正在计算权重矩阵 (这可能需要一些时间)...")
        if self.M == 0:
            print(" -> 无查询数据，跳过此步骤。")
            self.weights_matrix = None
            return

        num_cells = self.n_rows * self.n_cols
        # 使用 lil_matrix 格式的稀疏矩阵，它适合于逐个元素地构建矩阵
        self.weights_matrix = lil_matrix((self.M, num_cells), dtype=np.float32)

        # 预计算一些值，用于将地理坐标快速映射到网格索引
        lon_min_bound, lat_min_bound = self.lon_bounds[0], self.lat_bounds[0]

        # 使用 tqdm 包装循环，以显示一个漂亮的进度条
        for i in tqdm(range(self.M), desc="Calculating Weights"):
            circle_info = self.query_circles_info[i]
            center_point = circle_info['center']
            radius = circle_info['radius']

            # 使用 .buffer() 方法从圆心和半径创建圆形的 Shapely 对象
            circle_poly = center_point.buffer(radius)
            
            # --- 关键优化：边界框筛选 ---
            # 1. 获取圆的地理边界 (minx, miny, maxx, maxy)
            circ_lon_min, circ_lat_min, circ_lon_max, circ_lat_max = circle_poly.bounds

            # 2. 将地理边界转换为网格的行列索引范围
            # np.floor/ceil 确保我们覆盖所有可能接触到的网格
            start_col = int(np.floor((circ_lon_min - lon_min_bound) / self.cell_width))
            end_col = int(np.ceil((circ_lon_max - lon_min_bound) / self.cell_width))
            start_row = int(np.floor((circ_lat_min - lat_min_bound) / self.cell_height))
            end_row = int(np.ceil((circ_lat_max - lat_min_bound) / self.cell_height))

            # 3. 裁剪索引范围，确保它们不出界
            start_col = max(0, start_col)
            end_col = min(self.n_cols, end_col)
            start_row = max(0, start_row)
            end_row = min(self.n_rows, end_row)
            # --- 优化结束 ---

            # 现在，我们只在筛选出的这个小得多的子网格内进行精确计算
            for r in range(start_row, end_row):
                for c in range(start_col, end_col):
                    cell_poly = self.grid_polygons[r, c]
                    
                    # 只有当两个几何体的边界框重叠时，才进行昂贵的相交计算
                    if circle_poly.intersects(cell_poly):
                        intersection_area = circle_poly.intersection(cell_poly).area
                        
                        if intersection_area > 0:
                            weight = intersection_area / self.cell_area
                            # 将二维的网格索引 (r, c) 转换为一维的列索引 j
                            j = r * self.n_cols + c
                            self.weights_matrix[i, j] = weight

        # 将 lil_matrix 转换为 CSR (Compressed Sparse Row) 格式
        # CSR 格式在进行矩阵乘法等数学运算时效率更高
        self.weights_matrix = self.weights_matrix.tocsr()
        
        print("权重矩阵计算完毕。")
        print(f" -> 矩阵形状: {self.weights_matrix.shape}")
        # .nnz 是稀疏矩阵中非零元素的数量
        fill_ratio = self.weights_matrix.nnz / (self.M * num_cells) * 100 if (self.M * num_cells) > 0 else 0
        print(f" -> 矩阵填充率 (非零元素占比): {fill_ratio:.4f}%")

    def solve(self, k_vector, lambda_reg=0.1, solver='ECOS'):
        print("步骤 4: 正在构建并求解优化问题...")
        if self.weights_matrix is None:
             raise RuntimeError("权重矩阵为空或未计算。")
        
        # 检查传入的 k_vector 维度是否与权重矩阵匹配
        if self.weights_matrix.shape[0] != len(k_vector):
            raise ValueError(f"权重矩阵的行数 ({self.weights_matrix.shape[0]}) 与 k_vector 的长度 ({len(k_vector)}) 不匹配!")

        num_cells = self.n_rows * self.n_cols
        n = cp.Variable(num_cells, nonneg=True, name='density_vector')
        
        # --- 核心修改 ---
        # 不再自己创建 k_vector，而是直接使用从外部传入的参数
        data_fidelity_term = cp.sum_squares(self.weights_matrix @ n - k_vector)
        # --- 修改结束 ---

        n_reshaped = cp.reshape(n, self.grid_shape)
        regularization_term = cp.tv(n_reshaped)
        objective = cp.Minimize(data_fidelity_term + lambda_reg * regularization_term)
        problem = cp.Problem(objective)
        print(" -> 开始使用 CVXPY 求解器...")
        problem.solve(solver=solver, verbose=False)
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            print(f"优化问题求解成功！最终状态: {problem.status}")
            self.density_map = n.value.reshape(self.grid_shape)
        else:
            print(f"警告: 优化问题求解失败。求解器状态: {problem.status}")
            self.density_map = np.zeros(self.grid_shape)


    def visualize_density_heatmap(self, output_path=None, title='Reconstructed Density'):
        """
        将求解出的密度图可视化为热力图。
        """
        if self.density_map is None:
            print("错误: 密度图尚未生成。请先调用 solve() 方法。")
            return

        print("步骤 5: 正在生成可视化热力图...")
        plt.figure(figsize=(10, 10 * self.n_rows / self.n_cols))
        plt.imshow(self.density_map, cmap='hot', origin='lower',
                   extent=[self.lon_bounds[0], self.lon_bounds[1],
                           self.lat_bounds[0], self.lat_bounds[1]])
        plt.colorbar(label='Estimated Number of Points')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title(title)
        plt.grid(True, linestyle='--', alpha=0.5)

        if output_path:
            plt.savefig(output_path, dpi=300)
            print(f"热力图已保存至: {output_path}")
        else:
            plt.show()
        plt.close()

    def run(self, k_vector, lambda_reg=0.1, solver='ECOS'):
        self._prepare_grid()
        self._prepare_query_circles()
        self._calculate_weights_matrix()
        # 将 k_vector 传递给 solve 方法
        self.solve(k_vector=k_vector, lambda_reg=lambda_reg, solver=solver)
        self.visualize_density_heatmap