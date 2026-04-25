import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Tuple, Dict, Union
import os
from matplotlib.patches import Circle

# 定义点的类型别名
Point = Tuple[float, float]
Bounds = Dict[str, Tuple[float, float]]
KnnResult = Tuple[Point, List[Point]]



def calculate_initial_densities(knn_results: List[KnnResult], N: int, bounds: Bounds) -> np.ndarray:
    """
    根据 KNN 查询结果计算初始密度，并返回一个包含有值和零值的网格。
    """
    density_grid = np.zeros((N, N), dtype=float)

    lon_min, lon_max = bounds['lon_bounds']
    lat_min, lat_max = bounds['lat_bounds']

    euclidean_distance = lambda p1, p2: np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    for query_point, result_points in knn_results:
        if not result_points:
            continue

        distances = [euclidean_distance(query_point, p) for p in result_points]
        max_dist = max(distances)

        if max_dist == 0:
            continue

        k = len(result_points)
        density_contribution = k / max_dist

        lon, lat = query_point
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            continue

        norm_lon = (lon - lon_min) / (lon_max - lon_min) if (lon_max - lon_min) > 0 else 0
        norm_lat = (lat - lat_min) / (lat_max - lat_min) if (lat_max - lat_min) > 0 else 0

        col = int(norm_lon * N)
        row = int(norm_lat * N)

        if col == N: col = N - 1
        if row == N: row = N - 1

        row = N - 1 - row

        density_grid[row, col] += density_contribution

    return density_grid


def perform_idw_interpolation(initial_grid: np.ndarray, N: int, bounds: Bounds) -> np.ndarray:
    """
    对初始密度网格中的零值进行 IDW 插值。
    """
    interpolated_grid = initial_grid.copy()
    p = 2

    lon_min, lon_max = bounds['lon_bounds']
    lat_min, lat_max = bounds['lat_bounds']
    lon_step = (lon_max - lon_min) / N
    lat_step = (lat_max - lat_min) / N

    known_coords = [(r, c) for r in range(N) for c in range(N) if initial_grid[r, c] > 0]
    known_values = [initial_grid[r, c] for r, c in known_coords]

    if not known_coords:
        return interpolated_grid

    known_points_coords = []
    for r, c in known_coords:
        center_lon = lon_min + (c + 0.5) * lon_step
        center_lat = lat_min + ((N - 1 - r) + 0.5) * lat_step
        known_points_coords.append((center_lon, center_lat))

    euclidean_distance = lambda p1, p2: np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    for r_target in range(N):
        for c_target in range(N):
            if interpolated_grid[r_target, c_target] == 0:
                target_lon = lon_min + (c_target + 0.5) * lon_step
                target_lat = lat_min + ((N - 1 - r_target) + 0.5) * lat_step
                current_point = (target_lon, target_lat)

                sum_weights = 0.0
                sum_values = 0.0

                for i in range(len(known_coords)):
                    dist = euclidean_distance(current_point, known_points_coords[i])

                    if dist == 0:
                        sum_values = known_values[i]
                        sum_weights = 1.0
                        break

                    weight = 1 / (dist ** p)
                    sum_weights += weight
                    sum_values += weight * known_values[i]

                if sum_weights > 0:
                    interpolated_grid[r_target, c_target] = sum_values / sum_weights

    return interpolated_grid


def generate_idw_density_grid(knn_results: List[KnnResult], N: int, bounds: Bounds) -> np.ndarray:
    """
    主函数：根据 KNN 查询结果生成一个 IDW 密度网格。
    """
    # if os.path.exists("./density_cache/idw.npy"):
    #     print(f"加载缓存: ./density_cache/idw.npy")
    #     return np.load("./density_cache/idw.npy")
    # 1. 计算初始密度网格
    print("计算初始密度网格...")
    # input("按回车继续...")
    initial_grid = calculate_initial_densities(knn_results, N, bounds)

    # 2. 对初始网格进行 IDW 插值
    final_grid = perform_idw_interpolation(initial_grid, N, bounds)

    print("绘图")
    visualize_density_grids(knn_results, initial_grid, final_grid, N, bounds)
    print("完成")
    return final_grid


def visualize_density_grids(knn_results: List[KnnResult], initial_grid: np.ndarray, final_grid: np.ndarray, N: int, bounds: Bounds):
    """
    可视化 KNN 结果、初始密度网格和 IDW 插值后的密度网格。
    """
    # 先根据存储路径判断一下
    # 获取当前脚本文件的绝对路径
    script_path = os.path.abspath(__file__)
    # 获取该文件所在的目录
    script_dir = os.path.dirname(script_path)
    # 将目录和文件名拼接成完整的保存路径
    save_path = os.path.join(script_dir, "density_visualization.png")
    # if os.path.exists(save_path):
    #     return

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    lon_min, lon_max = bounds['lon_bounds']
    lat_min, lat_max = bounds['lat_bounds']

    # --- 图1: KNN 结果可视化 ---
    ax = axes[0]
    for query_point, result_points in knn_results:
        if not result_points:
            continue
        
        # 计算最远距离作为圆的半径
        distances = [np.sqrt((query_point[0] - p[0])**2 + (query_point[1] - p[1])**2) for p in result_points]
        max_dist = max(distances) if distances else 0

        # 绘制查询点
        ax.plot(query_point[0], query_point[1], 'o', color='blue', markersize=5, label='Query Point' if query_point == knn_results[0][0] else "")
        # 绘制结果点
        for p in result_points:
            ax.plot(p[0], p[1], 'x', color='red', markersize=4, label='Result Point' if p == result_points[0] and query_point == knn_results[0][0] else "")
        
        # 绘制表示KNN范围的圆
        if max_dist > 0:
            circle = Circle(query_point, max_dist, color='green', fill=False, linestyle='--', alpha=0.5, label='KNN Range' if query_point == knn_results[0][0] else "")
            ax.add_patch(circle)
            
    ax.set_title('KNN Query Results')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    # 避免重复的legend条目
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())
    ax.set_aspect('equal', adjustable='box')


    # --- 图2: 初始密度网格可视化 ---
    ax = axes[1]
    sns.heatmap(initial_grid, cmap="viridis", ax=ax, cbar=True,
                xticklabels=False, yticklabels=False)
    ax.set_title('Initial Density Grid (Before IDW)')
    ax.set_xlabel('Grid Column')
    ax.set_ylabel('Grid Row')


    # --- 图3: IDW 插值后的密度网格可视化 ---
    ax = axes[2]
    sns.heatmap(final_grid, cmap="viridis", ax=ax, cbar=True,
                xticklabels=False, yticklabels=False)
    ax.set_title('Final Density Grid (After IDW)')
    ax.set_xlabel('Grid Column')
    ax.set_ylabel('Grid Row')

    plt.tight_layout()

    # --- 2. 构建绝对保存路径 ---
    # 获取当前脚本文件的绝对路径
    script_path = os.path.abspath(__file__)
    # 获取该文件所在的目录
    script_dir = os.path.dirname(script_path)
    # 将目录和文件名拼接成完整的保存路径
    save_path = os.path.join(script_dir, "density_visualization.png")
    
    # --- 3. 使用绝对路径保存图片 ---
    plt.savefig(save_path, dpi=300)
    print(f"图片已保存至: {save_path}") # 打印完整的保存路径
    
    plt.close()

# --- 示例用法 ---
if __name__ == "__main__":
    # 示例数据
    # 注意：为了更好地展示，这里的经纬度范围和点分布需要合理设计
    # 假设一个小的地理区域，例如某个城市的局部范围
    example_bounds: Bounds = {
        'lon_bounds': (139.70, 139.80),  # 经度范围
        'lat_bounds': (35.60, 35.70)   # 纬度范围
    }
    example_N = 20 # 网格大小

    # 模拟一些 KNN 查询结果
    # query_point: (lon, lat)
    # result_points: [(lon1, lat1), (lon2, lat2), ...]
    example_knn_results: List[KnnResult] = [
        ((139.72, 35.62), [(139.71, 35.61), (139.73, 35.63), (139.715, 35.625)]),
        ((139.75, 35.65), [(139.74, 35.64), (139.76, 35.66), (139.755, 35.655), (139.745, 35.65)]),
        ((139.78, 35.68), [(139.77, 35.67), (139.79, 35.69)]),
        ((139.73, 35.67), [(139.725, 35.665), (139.735, 35.675)]),
        ((139.76, 35.61), [(139.75, 35.605), (139.765, 35.615), (139.77, 35.60)]),
    ]

    # 生成密度网格
    initial_density_grid = calculate_initial_densities(example_knn_results, example_N, example_bounds)
    final_density_grid = generate_idw_density_grid(example_knn_results, example_N, example_bounds)

    # 可视化结果
    visualize_density_grids(example_knn_results, initial_density_grid, final_density_grid, example_N, example_bounds)