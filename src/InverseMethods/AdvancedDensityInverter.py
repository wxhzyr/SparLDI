import numpy as np
import cvxpy as cp
from shapely.geometry import Point
from scipy.sparse import lil_matrix
from tqdm import tqdm


from .DensityInverter import DensityInverter
from scipy.sparse import coo_matrix


# src/AdvancedDensityInverter.py (最终修正版)

# ... (imports: numpy, cvxpy, Point, box, tqdm, coo_matrix, DensityInverter) ...
from .DensityInverter import DensityInverter
from scipy.sparse import coo_matrix
import numpy as np

class AdvancedDensityInverter(DensityInverter):
    # --- 修正点 1: __init__ ---
    # 彻底移除 self.k 的概念，因为它对每个查询都是可变的
    def __init__(self, query_results, lat_bounds, lon_bounds, grid_shape=(100, 100)):
        super().__init__(query_results, lat_bounds, lon_bounds, grid_shape)
        self.annulus_constraints_info = None
        print("高级反演器 (动态K最终版) 初始化完成。")

    # _prepare_annulus_constraints 方法本身是正确的，无需修改
    def _prepare_annulus_constraints(self):
        # ... (代码与上一版完全相同，它已经能正确处理可变k) ...
        print("步骤 2 (高级): 正在准备圆环约束...")
        self.annulus_constraints_info = []
        for query_point_coords, result_points_coords in self.query_results:
            if not result_points_coords: continue
            
            distances = np.linalg.norm(np.array(result_points_coords) - np.array(query_point_coords), axis=1)
            sorted_distances = np.sort(distances)
            
            # 过滤掉半径为0的奇异情况 (例如查询点恰好是数据集中的一个点)
            if sorted_distances[0] < 1e-9:
                # print(f"警告: 查询 {query_point_coords} 包含一个距离为0的点，已跳过。")
                continue

            self.annulus_constraints_info.append({
                'center': Point(query_point_coords),
                'sorted_radii': sorted_distances
            })
        print(f"圆环约束准备完毕。共 {len(self.annulus_constraints_info)} 个有效查询。")
    

    # --- 修正点 2: _calculate_weights_matrix ---
    # 这是最关键的修正，使其循环的次数与每个查询的真实点数匹配
    def _calculate_weights_matrix(self):
        print("步骤 3 (高级): 正在动态构建权重矩阵...")
        if not self.annulus_constraints_info:
            self.weights_matrix = None
            return

        num_cells = self.n_rows * self.n_cols
        lon_min_bound, lat_min_bound = self.lon_bounds[0], self.lat_bounds[0]
        
        rows, cols, data = [], [], []
        constraint_row_index = 0

        for query_info in tqdm(self.annulus_constraints_info, desc="Calculating Advanced Weights"):
            center = query_info['center']
            sorted_radii = query_info['sorted_radii']
            
            # --- 关键修正：这里的循环次数是 len(sorted_radii)，即 k_i ---
            for j in range(len(sorted_radii)):
                # ... (定义 constraint_shape 的逻辑不变) ...
                if j == 0:
                    constraint_shape = center.buffer(sorted_radii[j])
                else:
                    outer_circle = center.buffer(sorted_radii[j])
                    inner_circle = center.buffer(sorted_radii[j-1])
                    constraint_shape = outer_circle.difference(inner_circle)

                # ... (计算与网格重叠的逻辑不变) ...
                min_lon, min_lat, max_lon, max_lat = constraint_shape.bounds
                start_c = max(0, int(np.floor((min_lon - lon_min_bound) / self.cell_width)))
                end_c = min(self.n_cols, int(np.ceil((max_lon - lon_min_bound) / self.cell_width)))
                start_r = max(0, int(np.floor((min_lat - lat_min_bound) / self.cell_height)))
                end_r = min(self.n_rows, int(np.ceil((max_lat - lat_min_bound) / self.cell_height)))

                for r in range(start_r, end_r):
                    for c in range(start_c, end_c):
                        cell_poly = self.grid_polygons[r, c]
                        if constraint_shape.intersects(cell_poly):
                            area = constraint_shape.intersection(cell_poly).area
                            if area > 1e-12:
                                weight = area / self.cell_area
                                cell_idx = r * self.n_cols + c
                                rows.append(constraint_row_index)
                                cols.append(cell_idx)
                                data.append(weight)
                
                constraint_row_index += 1
        
        num_total_constraints = constraint_row_index
        self.weights_matrix = coo_matrix((data, (rows, cols)), shape=(num_total_constraints, num_cells)).tocsr()
        print(f"高级权重矩阵计算完毕。总约束数: {num_total_constraints}")

    # solve 和 run 方法无需修改，它们已经是通用的了
    def solve(self, lambda_reg=0.1, solver='gurobi', total_points_N=None):
        # 这个方法现在是完全通用的，无需再做修改
        print("步骤 4 (高级): 正在构建并求解优化问题...")
        if self.weights_matrix is None: raise RuntimeError("权重矩阵未计算。")

        num_constraints = self.weights_matrix.shape[0]
        num_cells = self.n_rows * self.n_cols
        n = cp.Variable(num_cells, nonneg=True)

        k_vector = np.ones(num_constraints)
        
        data_fidelity_term = cp.sum_squares(self.weights_matrix @ n - k_vector)
        # ... (后续代码完全不变) ...
        n_reshaped = cp.reshape(n, self.grid_shape)
        regularization_term = cp.tv(n_reshaped)
        objective = cp.Minimize(data_fidelity_term + lambda_reg * regularization_term)


        constraints = []
        if total_points_N is not None:
            print(f"  -> 已添加全局约束：总点数 = {total_points_N}")
            # 定义全局总数约束
            global_sum_constraint = (cp.sum(n) == total_points_N)
            constraints.append(global_sum_constraint)

        problem = cp.Problem(objective, constraints)
        problem.solve(solver=solver, verbose=True)

        # ... (后续代码完全不变) ...
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            print(f"优化问题求解成功！最终状态: {problem.status}")
            self.density_map = n.value.reshape(self.grid_shape)
        else:
            print(f"警告: 优化问题求解失败。求解器状态: {problem.status}")
            self.density_map = np.zeros(self.grid_shape)

    # run 方法和 visualize_density_heatmap 方法也无需修改
    def run(self, lambda_reg=0.1, solver='gurobi', total_points_N=None):
        self._prepare_grid()
        self._prepare_annulus_constraints()
        self._calculate_weights_matrix()
        self.solve(lambda_reg, solver, total_points_N=total_points_N)


# import numpy as np
# import cvxpy as cp
# from shapely.geometry import Point
# from scipy.sparse import coo_matrix
# from tqdm import tqdm
# import joblib # You'll need to install joblib: pip install joblib

# from .DensityInverter import DensityInverter

# # Helper function for parallel processing.
# # It must be a top-level function or a static method so that 'joblib' can pickle it.
# def _process_single_query(query_info, grid_params):
#     """
#     Processes a single query to calculate its contribution to the weights matrix.
    
#     Returns:
#         A tuple containing (rows, cols, data, num_constraints) for this query.
#     """
#     # Unpack parameters
#     center = query_info['center']
#     sorted_radii = query_info['sorted_radii']
#     n_rows, n_cols = grid_params['n_rows'], grid_params['n_cols']
#     lon_min_bound, lat_min_bound = grid_params['lon_min_bound'], grid_params['lat_min_bound']
#     cell_width, cell_height = grid_params['cell_width'], grid_params['cell_height']
#     cell_area = grid_params['cell_area']
#     grid_polygons = grid_params['grid_polygons']

#     rows, cols, data = [], [], []
#     num_constraints = len(sorted_radii)

#     # This loop calculates weights for a single query's annuli.
#     # The row indices here are local (0 to k_i - 1). They will be offset later.
#     for j in range(num_constraints):
#         if j == 0:
#             constraint_shape = center.buffer(sorted_radii[j])
#         else:
#             outer_circle = center.buffer(sorted_radii[j])
#             inner_circle = center.buffer(sorted_radii[j-1])
#             constraint_shape = outer_circle.difference(inner_circle)
        
#         # Bounding box calculation to reduce search space
#         min_lon, min_lat, max_lon, max_lat = constraint_shape.bounds
#         start_c = max(0, int(np.floor((min_lon - lon_min_bound) / cell_width)))
#         end_c = min(n_cols, int(np.ceil((max_lon - lon_min_bound) / cell_width)))
#         start_r = max(0, int(np.floor((min_lat - lat_min_bound) / cell_height)))
#         end_r = min(n_rows, int(np.ceil((max_lat - lat_min_bound) / cell_height)))

#         for r in range(start_r, end_r):
#             for c in range(start_c, end_c):
#                 cell_poly = grid_polygons[r, c]
#                 if constraint_shape.intersects(cell_poly):
#                     # This is the most expensive operation
#                     area = constraint_shape.intersection(cell_poly).area
#                     if area > 1e-12:
#                         weight = area / cell_area
#                         cell_idx = r * n_cols + c
                        
#                         # j is the local constraint index for this query
#                         rows.append(j) 
#                         cols.append(cell_idx)
#                         data.append(weight)
                        
#     return (rows, cols, data, num_constraints)


# class AdvancedDensityInverterOptimized(AdvancedDensityInverter):
    
#     def __init__(self, query_results, lat_bounds, lon_bounds, grid_shape=(100, 100)):
#         super().__init__(query_results, lat_bounds, lon_bounds, grid_shape)
#         print("Optimized Advanced Inverter Initialized.")

#     def _calculate_weights_matrix(self, n_jobs=-1):
#         """
#         Calculates the weights matrix using parallel processing.
#         This version provides a simple printout each time a parallel task is completed.
#         """
#         print(f"步骤 3 (高级/并行): 准备在 {joblib.cpu_count()} 个 CPU 核上并行计算权重矩阵...")
#         if not self.annulus_constraints_info:
#             self.weights_matrix = None
#             return

#         num_cells = self.n_rows * self.n_cols
        
#         grid_params = {
#             'n_rows': self.n_rows, 'n_cols': self.n_cols,
#             'lon_min_bound': self.lon_bounds[0], 'lat_min_bound': self.lat_bounds[0],
#             'cell_width': self.cell_width, 'cell_height': self.cell_height,
#             'cell_area': self.cell_area,
#             'grid_polygons': self.grid_polygons
#         }

#         print("--> 正在创建所有计算任务...")
#         tasks = [
#             joblib.delayed(_process_single_query)(query_info, grid_params)
#             for query_info in self.annulus_constraints_info
#         ]
        
#         total_tasks = len(tasks)
#         print(f"--> 任务创建完毕 ({total_tasks}个)。开始并行计算...")

#         # --- 这里是核心修改 ---
#         # 1. 创建 Parallel 对象，但不立即执行
#         parallel_executor = joblib.Parallel(n_jobs=n_jobs)
        
#         # 2. 调用对象以获取结果迭代器，并在循环中处理
#         completed_count = 0
#         all_results = [] # 用于收集所有返回的结果

#         # 这个 for 循环会在每个任务完成时迭代一次
#         for result in parallel_executor(tasks):
#             completed_count += 1
#             # 在这里，我们执行您想要的操作：打印一条消息
#             print(f"一个任务组已计算完成。当前进度: {completed_count}/{total_tasks}")
            
#             # 将完成的结果存起来，以便后续统一处理
#             all_results.append(result)

#         # --- 所有任务都完成后，才开始聚合 ---
#         print("\n--> 所有并行作业已全部完成。正在聚合最终结果...")
#         all_rows, all_cols, all_data = [], [], []
#         total_constraints = 0
        
#         for res_rows, res_cols, res_data, num_constraints in all_results:
#             if num_constraints == 0:
#                 continue
            
#             offset_rows = [r + total_constraints for r in res_rows]
            
#             all_rows.extend(offset_rows)
#             all_cols.extend(res_cols)
#             all_data.extend(res_data)
            
#             total_constraints += num_constraints

#         self.weights_matrix = coo_matrix(
#             (all_data, (all_rows, all_cols)), 
#             shape=(total_constraints, num_cells)
#         ).tocsr()
#         print(f"高级权重矩阵计算完毕。总约束数: {total_constraints}")

#     # Override the run method to call the new parallel version
#     def run(self, lambda_reg=0.1, solver='gurobi', n_jobs=-2):
#         self._prepare_grid()
#         self._prepare_annulus_constraints()
#         # Call the new parallel method
#         self._calculate_weights_matrix(n_jobs=n_jobs) 
#         self.solve(lambda_reg, solver)