# 初始化MLP+Attention
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import math
import h3
import numpy as np
import os
from typing import Dict, List, Optional, Tuple

try:
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    SHAPELY_AVAILABLE = True
except Exception:
    # bind names to avoid static analysis / lint errors elsewhere
    Point = None
    Polygon = None
    unary_union = None
    SHAPELY_AVAILABLE = False

# ======================
# 1. 模型定义与训练函数 (保持不变)
# ======================


def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * R * math.asin(math.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    y = math.sin(d_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(
        d_lambda
    )
    return math.atan2(y, x)


def z_encode_latlon(lat, lon, n_bits=16):
    """
    Computes the Z-order curve value (Morton code) for a given latitude and longitude.

    Args:
        lat (float): Latitude, in the range [-90, 90].
        lon (float): Longitude, in the range [-180, 180].
        n_bits (int): The number of bits to use for each coordinate's integer representation.
                      The total number of bits in the Z-value will be 2 * n_bits.

    Returns:
        int: The Z-order curve value.
    """
    # 1. Normalize coordinates to the range [0, 1]
    # Add offsets to make the ranges non-negative before scaling
    norm_lat = (lat + 90.0) / 180.0
    norm_lon = (lon + 180.0) / 360.0

    # 2. Discretize to integer grid
    # The grid size is 2^n_bits by 2^n_bits
    max_val = 1 << n_bits  # This is equivalent to 2**n_bits
    int_lat = int(norm_lat * max_val)
    int_lon = int(norm_lon * max_val)

    # Clamp values to be safe, though they should be in range if input is valid
    int_lat = max(0, min(int_lat, max_val - 1))
    int_lon = max(0, min(int_lon, max_val - 1))

    # 3. Interleave bits
    z_value = 0
    for i in range(n_bits):
        # Get the i-th bit of each integer
        lat_bit = (int_lat >> i) & 1
        lon_bit = (int_lon >> i) & 1

        # Shift and place the bits into the z_value
        # The longitude bit goes to position 2*i, latitude to 2*i + 1
        z_value |= lon_bit << (2 * i)
        z_value |= lat_bit << (2 * i + 1)

    return z_value


def precompute_neighbors(h3_list, h3_dict, k=6, max_neighbors=1500, device="cuda"):
    neighbors_data = {}
    for h in h3_list:
        lat_j, lon_j = h3.cell_to_latlng(h)
        neighbors = []
        for i in range(1, k + 1):
            tmp = [n for n in h3.grid_ring(h, i) if n in h3_dict and n != h]
            neighbors.extend(tmp)
            if len(neighbors) > max_neighbors:
                break
        if len(neighbors) > max_neighbors:
            neighbors = neighbors[:max_neighbors]
        neighbor_vals, spatial_feats = [], []
        for n in neighbors:
            neighbor_vals.append(h3_dict[n])
            lat_i, lon_i = h3.cell_to_latlng(n)
            dist = haversine_distance(lat_i, lon_i, lat_j, lon_j)
            angle = bearing(lat_i, lon_i, lat_j, lon_j)
            spatial_feats.append([dist, angle])
        while len(neighbor_vals) < max_neighbors:
            spatial_feats.append([0.0, 0.0])
            neighbor_vals.append(0.0)
        neighbors_data[h] = {
            "neighbor_vals": torch.tensor(
                neighbor_vals, dtype=torch.float32, device=device
            ),
            "spatial_feats": torch.tensor(
                spatial_feats, dtype=torch.float32, device=device
            ),
        }
    return neighbors_data


def _collect_visible_neighbors(
    target_h3,
    visible_h3_set,
    h3_dict,
    k=2,
    max_neighbors=6,
):
    """
    为目标单元收集仅来自可见锚点集合的邻居，并按距离升序截取前 max_neighbors。
    """
    lat_t, lon_t = h3.cell_to_latlng(target_h3)
    candidate_neighbors = []

    for ring_idx in range(1, k + 1):
        ring_neighbors = [
            n for n in h3.grid_ring(target_h3, ring_idx) if n in visible_h3_set and n != target_h3
        ]
        for n in ring_neighbors:
            lat_n, lon_n = h3.cell_to_latlng(n)
            dist = haversine_distance(lat_n, lon_n, lat_t, lon_t)
            angle = bearing(lat_n, lon_n, lat_t, lon_t)
            candidate_neighbors.append((n, dist, angle))

    if not candidate_neighbors:
        return None, None, None

    candidate_neighbors.sort(key=lambda x: x[1])
    selected = candidate_neighbors[:max_neighbors]

    neighbor_vals, spatial_feats, neighbor_mask = [], [], []
    for n, dist, angle in selected:
        neighbor_vals.append(h3_dict[n])
        spatial_feats.append([dist, angle])
        neighbor_mask.append(1.0)

    while len(neighbor_vals) < max_neighbors:
        neighbor_vals.append(0.0)
        spatial_feats.append([0.0, 0.0])
        neighbor_mask.append(0.0)

    return neighbor_vals, spatial_feats, neighbor_mask


def build_training_batch(
    h3_list,
    h3_dict,
    neighbors_data=None,
    mask_ratio=0.2,
    k=2,
    max_neighbors=6,
    device="cuda",
):
    available_h3 = [h for h in h3_list if h in h3_dict]
    if len(available_h3) < 1 / mask_ratio:
        return None, None, None, None
    masked_h3 = random.sample(available_h3, int(len(available_h3) * mask_ratio))
    masked_h3_set = set(masked_h3)
    visible_h3_set = set(available_h3) - masked_h3_set

    batch_neighbor_values, batch_spatial_features, batch_neighbor_masks, batch_targets = [], [], [], []

    for h in masked_h3:
        neighbor_vals, spatial_feats, neighbor_mask = _collect_visible_neighbors(
            target_h3=h,
            visible_h3_set=visible_h3_set,
            h3_dict=h3_dict,
            k=k,
            max_neighbors=max_neighbors,
        )
        if neighbor_vals is None:
            continue
        batch_neighbor_values.append(neighbor_vals)
        batch_spatial_features.append(spatial_feats)
        batch_neighbor_masks.append(neighbor_mask)
        batch_targets.append(h3_dict[h])

    if not batch_neighbor_values:
        return None, None, None, None

    return (
        torch.tensor(batch_neighbor_values, dtype=torch.float32, device=device),
        torch.tensor(batch_spatial_features, dtype=torch.float32, device=device),
        torch.tensor(batch_neighbor_masks, dtype=torch.float32, device=device),
        torch.tensor(batch_targets, dtype=torch.float32, device=device),
    )


class SpatialAttention(nn.Module):
    def __init__(self, hidden_dim=32, d_k=32):
        super().__init__()
        self.d_k = d_k

        self.d_count = hidden_dim
        self.d_dist = hidden_dim
        self.d_angle = hidden_dim
        self.d_e = self.d_count + self.d_dist + self.d_angle

        # 三段式可学习嵌入参数：count / distance / angle
        self.e_count = nn.Parameter(torch.randn(self.d_count) * 0.02)
        self.e_dist = nn.Parameter(torch.randn(self.d_dist) * 0.02)
        self.e_angle = nn.Parameter(torch.randn(self.d_angle) * 0.02)

        self.W_Q = nn.Linear(self.d_e, d_k, bias=False)
        self.W_K = nn.Linear(self.d_e, d_k, bias=False)
        self.W_V = nn.Linear(self.d_e, d_k, bias=False)

    def _build_embedding(self, neighbor_values, spatial_features):
        # e_{t,i} = [D_i * e^D; dist_{t,i} * e^{S1}; angle_{t,i} * e^{S2}]
        count_part = neighbor_values.unsqueeze(-1) * self.e_count.view(1, 1, -1)
        dist_part = spatial_features[..., 0:1] * self.e_dist.view(1, 1, -1)
        angle_part = spatial_features[..., 1:2] * self.e_angle.view(1, 1, -1)
        return torch.cat([count_part, dist_part, angle_part], dim=-1)

    def forward(self, neighbor_values, spatial_features, neighbor_mask):
        E = self._build_embedding(neighbor_values, spatial_features)

        Q = self.W_Q(E)
        K = self.W_K(E)
        V = self.W_V(E)

        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_k)

        key_mask = neighbor_mask.unsqueeze(1)
        scores = scores.masked_fill(key_mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        z = torch.matmul(attn_weights, V)

        query_mask = neighbor_mask.unsqueeze(-1)
        z = z * query_mask
        return z


class SpatialMLPPredictor(nn.Module):
    def __init__(self, hidden_dim=32, d_k=32):
        super().__init__()
        self.attention = SpatialAttention(hidden_dim=hidden_dim, d_k=d_k)
        self.mlp_z = nn.Sequential(
            nn.Linear(d_k, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, neighbor_values, spatial_feats, neighbor_mask):
        z = self.attention(neighbor_values, spatial_feats, neighbor_mask)
        raw_scores = self.mlp_z(z).squeeze(-1)

        raw_scores = raw_scores.masked_fill(neighbor_mask == 0, -1e9)
        weights = F.softmax(raw_scores, dim=-1)

        pred = torch.sum(weights * neighbor_values, dim=-1)
        return pred


def train_model(
    h3_list,
    h3_dict,
    neighbors_data=None,
    num_epochs=100,
    lr=1e-3,
    batch_per_epoch=20,
    mask_ratio=0.25,
    k=2,
    max_neighbors=6,
    device="cuda",
):
    model = SpatialMLPPredictor(hidden_dim=32, d_k=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    for epoch in range(num_epochs):
        model.train()
        total_loss, valid_batches = 0.0, 0
        for _ in range(batch_per_epoch):
            neighbor_values, spatial_feats, neighbor_mask, targets = build_training_batch(
                h3_list,
                h3_dict,
                neighbors_data=neighbors_data,
                mask_ratio=mask_ratio,
                k=k,
                max_neighbors=max_neighbors,
                device=device,
            )
            if neighbor_values is None:
                continue
            preds = model(neighbor_values, spatial_feats, neighbor_mask)
            loss = loss_fn(preds, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            valid_batches += 1
        if valid_batches > 0 and epoch % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / valid_batches:.4f}"
            )
    print("模型训练完成。")
    return model


def predict_missing_values(
    h3_list, h3_dict, model, k=2, max_neighbors=6, device="cuda"
):
    model.eval()
    missing_h3 = [h for h in h3_list if h not in h3_dict]
    batch_neighbor_values, batch_spatial_features, batch_neighbor_masks, target_h3 = [], [], [], []
    visible_h3_set = set(h3_dict.keys())
    for h in missing_h3:
        neighbor_vals, spatial_feats, neighbor_mask = _collect_visible_neighbors(
            target_h3=h,
            visible_h3_set=visible_h3_set,
            h3_dict=h3_dict,
            k=k,
            max_neighbors=max_neighbors,
        )
        if neighbor_vals is None:
            continue
        batch_neighbor_values.append(neighbor_vals)
        batch_spatial_features.append(spatial_feats)
        batch_neighbor_masks.append(neighbor_mask)
        target_h3.append(h)
    if not batch_neighbor_values:
        print("没有足够邻居的信息来预测任何缺失值。")
        return dict(h3_dict)  #
    neighbor_values = torch.tensor(
        batch_neighbor_values, dtype=torch.float32, device=device
    )
    spatial_features = torch.tensor(
        batch_spatial_features, dtype=torch.float32, device=device
    )
    neighbor_mask = torch.tensor(
        batch_neighbor_masks, dtype=torch.float32, device=device
    )
    with torch.no_grad():
        predictions = model(neighbor_values, spatial_features, neighbor_mask).cpu().numpy()
    completed_h3_dict = dict(h3_dict)
    for h, pred in zip(target_h3, predictions):
        completed_h3_dict[h] = float(pred)
    return completed_h3_dict


# def predict_missing_values(h3_list, h3_dict, model, neighbors_data):
#     model.eval()
#     missing_h3 = [h for h in h3_list if h not in h3_dict]
#     batch_neighbor_values, batch_spatial_features, target_h3 = [], [], []
#     for h in missing_h3:
#         if h not in neighbors_data:
#             continue
#         batch_neighbor_values.append(neighbors_data[h]["neighbor_vals"])
#         batch_spatial_features.append(neighbors_data[h]["spatial_feats"])
#         target_h3.append(h)
#     if not batch_neighbor_values:
#         print("没有足够邻居的信息来预测任何缺失值。")
#         return dict(h3_dict)
#     neighbor_values = torch.stack(batch_neighbor_values)
#     spatial_features = torch.stack(batch_spatial_features)
#     with torch.no_grad():
#         predictions = model(neighbor_values, spatial_features).cpu().numpy()
#     completed_h3_dict = dict(h3_dict)
#     for h, pred in zip(target_h3, predictions):
#         completed_h3_dict[h] = float(pred)
#     return completed_h3_dict


# def generate_data_from_taxi(data_management, resolution=8):
#     inf_lats, inf_lngs = data_management.inf_data['latitude'].values, data_management.inf_data['longitude'].values
#     min_lat, max_lat = np.min(inf_lats), np.max(inf_lats)
#     min_lng, max_lng = np.min(inf_lngs), np.max(inf_lngs)
#     padding = 0.05
#     h3_grid_indices = set()
#     for lat_val in np.arange(min_lat - padding, max_lat + padding, 0.005):
#         for lng_val in np.arange(min_lng - padding, max_lng + padding, 0.005):
#             h3_grid_indices.add(h3.latlng_to_cell(lat_val, lng_val, resolution))
#     full_h3_list = list(h3_grid_indices)
#     print(f"Total H3 cells in defined bbox (resolution {resolution}): {len(full_h3_list)}")
#     ground_truth_full_h3_dict = {h: 0 for h in full_h3_list}
#     for h_idx in [h3.latlng_to_cell(lat, lng, resolution) for lat, lng in zip(inf_lats, inf_lngs)]:
#         if h_idx in ground_truth_full_h3_dict: ground_truth_full_h3_dict[h_idx] += 1
#     known_h3_values_dict = {}
#     if hasattr(data_management, 'knn_points') and data_management.knn_points:
#         for p in data_management.knn_points:
#             h_idx = h3.latlng_to_cell(p[1], p[0], resolution)
#             if h_idx in full_h3_list: known_h3_values_dict[h_idx] = known_h3_values_dict.get(h_idx, 0) + 1
#     print(f"Number of H3 cells with known values: {len(known_h3_values_dict)}")
#     return full_h3_list, known_h3_values_dict, ground_truth_full_h3_dict
# 确保在文件顶部有这些导入
from tqdm import tqdm

try:
    from shapely.geometry import Point, Polygon

    SHAPELY_AVAILABLE = True
except Exception:
    SHAPELY_AVAILABLE = False

# 请确保文件顶部有这个导入
from collections import defaultdict
from shapely.geometry import mapping  # 需要导入 mapping 来转换几何对象


def calculate_known_h3_with_amplification_optimized(
    full_h3_list, data_management, resolution=8
):
    """
    【您的两步走思路实现】先用点找到种子网格，再对这些网格进行增值计算。

    此版本严格遵循“先筛选，后计算”的逻辑，其中筛选步骤使用最高效的点映射方法。
    1. 种子筛选阶段：遍历所有KNN结果中的每一个点，使用 h3.latlng_to_cell()
       快速确定所有包含数据点的“种子网格”。
    2. 增值计算阶段：只遍历这些“种子网格”，并对每个网格执行完整的增值算法，
       即与所有KNN圆进行比较并计算外推密度。

    Args:
        data_management: 数据管理对象，包含 'knn_result'。
        resolution (int): H3 网格的分辨率。

    Returns:
        dict: 一个字典，键是 H3 单元格 ID，值是根据此策略计算出的密度。
    """
    if not SHAPELY_AVAILABLE:
        print("错误: Shapely 库不可用。")
        return {}
    if not hasattr(data_management, "knn_result") or not data_management.knn_result:
        print("错误: 'data_management.knn_result' 未找到或为空。")
        return {}
    assert Point is not None and Polygon is not None
    # ----------------------------------------------------------------
    # 阶段一：用最高效的点映射方式，找到所有“种子网格”
    # ----------------------------------------------------------------
    print("阶段一：正在通过点映射查找所有 '种子网格'...")
    seed_grids = set()
    all_points = []
    for _, _, _, _, points_list in data_management.knn_result:
        all_points.extend(points_list)

    for p_lng, p_lat in tqdm(all_points, desc="筛选种子网格"):
        seed_grids.add(h3.latlng_to_cell(p_lat, p_lng, resolution))

    print(f"筛选完成。共找到 {len(seed_grids)} 个包含数据点的 '种子网格'。")

    # ----------------------------------------------------------------
    # 阶段二：只在“种子网格”上执行完整的增值计算
    # ----------------------------------------------------------------
    print("阶段二：正在对 '种子网格' 进行增值计算...")
    # 预计算所有圆的几何对象
    all_circle_polys = []
    for cx, cy, radius, _, points_list in data_management.knn_result:
        try:
            circle_poly = Point(cx, cy).buffer(radius)
            all_circle_polys.append({"poly": circle_poly, "points": points_list})
        except Exception:
            all_circle_polys.append(None)

    # 预计算相关网格的几何对象和面积
    hex_polygons = {
        h: Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(h)])
        for h in seed_grids
    }
    hex_areas = {h: poly.area for h, poly in hex_polygons.items()}

    known_h3_values_dict = {}
    # 【核心】外循环现在遍历的是极小的“种子网格”集合
    for h in tqdm(seed_grids, desc="主计算"):
        grid_poly = hex_polygons[h]
        grid_area = hex_areas[h]
        amplified_counts = []

        # 内循环逻辑与之前版本完全一致
        for circle_data in all_circle_polys:
            if circle_data is None:
                continue

            circle_poly = circle_data["poly"]
            points_list = circle_data["points"]

            if not grid_poly.intersects(circle_poly):
                continue

            intersection_poly = grid_poly.intersection(circle_poly)
            if intersection_poly.is_empty:
                continue

            union_point_num = sum(
                1
                for p_lng, p_lat in points_list
                if intersection_poly.contains(Point(p_lng, p_lat))
            )

            # if union_point_num == 0:
            #     continue

            union_area = intersection_poly.area
            if union_area < 1e-6:
                union_area = 1e-6

            amplified_count = (grid_area / union_area) * union_point_num
            amplified_count = min(amplified_count, 3000)
            amplified_counts.append(amplified_count)

        if amplified_counts:
            final_value = sum(amplified_counts) / len(amplified_counts)
            known_h3_values_dict[h] = final_value

    print(
        f"基于点种子的增值策略计算完成。共生成了 {len(known_h3_values_dict)} 个具有密度的 H3 单元格。"
    )
    return known_h3_values_dict


# def calculate_known_h3_with_amplification(full_h3_list, data_management, resolution):
#     """
#     使用“增值网格点”策略计算已知 H3 单元格的密度值。

#     此策略的核心思想是外推密度。对于每个 H3 网格，它会查看所有与之相交的 KNN 圆。
#     如果一个圆与网格的相交区域内包含了一些点，该函数会根据这个局部密度推断出
#     整个网格应有的点数，计算公式为：(网格面积 / 相交面积) * 相交区域内的点数。
#     最后，将所有有价值的 KNN 圆产生的外推点数进行算术平均，作为该网格的最终密度值。

#     Args:
#         full_h3_list (list): 包含所有研究区域内 H3 单元格 ID 的列表。
#         data_management: 数据管理对象，必须包含一个 'knn_result' 属性。
#                          'knn_result' 应为一个列表，其中每个元素是一个元组，结构为
#                          (cx, cy, radius, total_count, points_list)，其中 points_list
#                          是该 KNN 圆内所有点的坐标列表 [(lng, lat), ...]
#         resolution (int): H3 网格的分辨率。

#     Returns:
#         dict: 一个字典，键是 H3 单元格 ID，值是根据增值策略计算出的密度。
#     """
#     if not SHAPELY_AVAILABLE:
#         print("错误: Shapely 库不可用。无法执行基于几何的增值计算。")
#         return {}

#     if not hasattr(data_management, 'knn_result') or not data_management.knn_result:
#         print("错误: 'data_management.knn_result' 未找到或为空。")
#         return {}
#     assert Point is not None and Polygon is not None
#     # 1. 预计算所有 H3 网格的多边形和面积，以提高效率
#     print("正在预计算 H3 网格的几何信息...")
#     hex_polygons = {}
#     hex_areas = {}
#     for h in tqdm(full_h3_list):
#         try:
#             boundary = h3.cell_to_boundary(h=h)
#             # Shapely 需要 (经度, 纬度) 顺序
#             poly = Polygon([(lng, lat) for lat, lng in boundary])
#             hex_polygons[h] = poly
#             hex_areas[h] = poly.area
#         except Exception as e:
#             print(f"警告: 无法处理 H3 单元格 {h}: {e}")
#             continue

#     known_h3_values_dict = {}

#     # 2. 遍历每一个 H3 网格
#     print("正在为每个网格计算增值密度...")
#     for h in tqdm(full_h3_list):
#         if h not in hex_polygons:
#             continue

#         grid_poly = hex_polygons[h]
#         grid_area = hex_areas[h]

#         amplified_counts = [] # 存储来自每个有价值查询的倍增点数 n1, n2, n3...

#         # 3. 对每一个网格，遍历所有的 KNN 查询圆
#         for (cx, cy, radius, _total_count, points_list) in data_management.knn_result:

#             # 创建查询圆的几何对象
#             try:
#                 circle_poly = Point(cx, cy).buffer(radius)
#             except Exception:
#                 continue # 如果 buffer 创建失败则跳过

#             # 快速判断是否相交，如果不相交则跳过，节省计算
#             if not grid_poly.intersects(circle_poly):
#                 continue

#             # 4. 计算落在相交区域内的点的数量 (union_point_num)
#             # 首先计算相交区域
#             intersection_poly = grid_poly.intersection(circle_poly)
#             if intersection_poly.is_empty:
#                 continue

#             union_point_num = 0
#             # 遍历该查询圆中的所有点
#             for (p_lng, p_lat) in points_list:
#                 # 判断点是否同时在网格和圆内（即在相交区域内）
#                 if intersection_poly.contains(Point(p_lng, p_lat)):
#                     union_point_num += 1

#             # 5. 判断查询是否有价值
#             # if union_point_num == 0:
#             #     continue # 没有价值的查询，跳过

#             # 6. 计算倍增点数
#             union_area = intersection_poly.area

#             # 安全检查，防止除以零或一个极小的数
#             if union_area < 1e-6:
#                 union_area = 1e-6

#             amplified_count = (grid_area / union_area) * union_point_num
#             amplified_count = min(amplified_count, 3000) # 限制最大值，防止异常值
#             amplified_counts.append(amplified_count)

#         # 7. 计算算术平均值
#         if amplified_counts:
#             # 如果列表不为空（即至少有一个有价值的查询）
#             final_value = sum(amplified_counts) / len(amplified_counts)
#             known_h3_values_dict[h] = final_value

#     print(f"增值策略计算完成。生成了 {len(known_h3_values_dict)} 个具有密度的 H3 单元格。")
#     return known_h3_values_dict

from src.Toolbox import DataManagement


def _build_h3_geometry_cache(full_h3_list):
    """预计算 H3 网格多边形、面积和边界框，供 Query Inversion 复用。"""
    if not SHAPELY_AVAILABLE:
        return [], [], [], []

    assert Point is not None and Polygon is not None

    cell_ids = []
    cell_polygons = []
    cell_areas = []
    cell_bounds = []

    for h in tqdm(full_h3_list):
        try:
            boundary = h3.cell_to_boundary(h=h)
            poly = Polygon([(lng, lat) for lat, lng in boundary])
            minx, miny, maxx, maxy = poly.bounds
            cell_ids.append(h)
            cell_polygons.append(poly)
            cell_areas.append(float(poly.area))
            cell_bounds.append((minx, miny, maxx, maxy))
        except Exception as e:
            print(f"警告: 无法处理 H3 单元格 {h}: {e}")

    return cell_ids, cell_polygons, cell_areas, cell_bounds


def _bbox_candidate_indices(cell_bounds, query_bounds):
    """用边界框快速筛掉不可能相交的单元。"""
    if len(cell_bounds) == 0:
        return np.empty((0,), dtype=np.int64)

    qminx, qminy, qmaxx, qmaxy = query_bounds
    mask = (
        (cell_bounds[:, 2] >= qminx)
        & (cell_bounds[:, 0] <= qmaxx)
        & (cell_bounds[:, 3] >= qminy)
        & (cell_bounds[:, 1] <= qmaxy)
    )
    return np.flatnonzero(mask)


def calculate_knonw_h3_vith_Query_Inversion(
    full_h3_list,
    data_management: DataManagement,
    resolution=7,
    cache_dir: str = "",
    epsilon: float = 1e-3,
    knn_k: int = 10,
    density_sample: float = 0.85,
    rho_epsilon: float = 1e-3,
):
    """
    按 Query Inversion / Jacobi 初始化方法估计 H3 单元密度。

    该实现对应：
    x_hat_h = sum_q w_{q,h} / sum_q (w_{q,h}^2 / |R_q|)
    其中 w_{q,h} = A_{q∩h} / A_h, 且当 w_{q,h} <= rho_epsilon 时置零。

    返回值与 calculate_known_h3_with_amplification 一致：
    一个 {h3_cell_id: estimated_count} 字典。
    """
    cache_root = cache_dir or "."
    os.makedirs(cache_root, exist_ok=True)

    ratio = getattr(data_management, "knn_query_ratio", "na")
    mode = getattr(data_management, "query_mode", "na")
    cache_key = (
        f"queryinv_res{resolution}_ratio{ratio}_mode{mode}_"
        f"rho{rho_epsilon}_knnK{knn_k}_sample{density_sample}.pkl"
    )
    print(f"缓存文件名: {cache_key}")
    cache_path = os.path.join(cache_root, cache_key)

    import pickle

    if os.path.exists(cache_path):
        print(f"检测到缓存文件 {cache_path}，正在加载...")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if not SHAPELY_AVAILABLE:
        print("错误: Shapely 库不可用。无法执行基于几何的 Query Inversion。")
        return {}

    if not hasattr(data_management, "knn_result") or not data_management.knn_result:
        print("错误: 'data_management.knn_result' 未找到或为空。")
        return {}

    assert Point is not None and Polygon is not None

    cell_ids, cell_polygons, cell_areas, cell_bounds = _build_h3_geometry_cache(
        full_h3_list
    )
    if not cell_ids:
        print("错误: 没有可用的 H3 单元格几何信息。")
        return {}

    cell_bounds_np = np.asarray(cell_bounds, dtype=np.float64)
    cell_areas_np = np.asarray(cell_areas, dtype=np.float64)

    numerator = np.zeros(len(cell_ids), dtype=np.float64)
    denominator = np.zeros(len(cell_ids), dtype=np.float64)

    used_queries = 0
    total_queries = len(data_management.knn_result)

    print("正在执行 Query Inversion 初始化...")
    for cx, cy, radius, total_count, _points in tqdm(
        data_management.knn_result, desc="Query inversion"
    ):
        response_count = float(total_count) if total_count is not None else 0.0
        if response_count <= 0:
            continue

        try:
            circle_poly = Point(cx, cy).buffer(radius, resolution=64)
        except Exception:
            continue
        if circle_poly.is_empty:
            continue

        query_bounds = circle_poly.bounds
        candidate_indices = _bbox_candidate_indices(cell_bounds_np, query_bounds)
        if candidate_indices.size == 0:
            continue

        inv_response = 1.0 / response_count
        used_queries += 1

        for idx in candidate_indices:
            poly = cell_polygons[idx]
            if not poly.intersects(circle_poly):
                continue

            inter = poly.intersection(circle_poly)
            if inter.is_empty:
                continue

            inter_area = float(inter.area)
            if inter_area <= 0:
                continue

            weight = inter_area / cell_areas_np[idx]
            if weight <= rho_epsilon:
                continue

            numerator[idx] += weight
            denominator[idx] += (weight * weight) * inv_response

    known_h3_values_dict = {}
    for idx, h in enumerate(cell_ids):
        denom = denominator[idx]
        if denom <= 0:
            continue
        value = numerator[idx] / denom
        if value > 0:
            known_h3_values_dict[h] = float(value)

    print(
        f"Query Inversion 初始化完成。使用了 {used_queries} / {total_queries} 个查询，"
        f"生成了 {len(known_h3_values_dict)} 个具有密度的 H3 单元格。"
    )

    with open(cache_path, "wb") as f:
        pickle.dump(known_h3_values_dict, f)

    return known_h3_values_dict


def calculate_known_h3_with_amplification(
    full_h3_list,
    data_management: DataManagement,
    resolution=7,
    cache_dir: str = "",
    epsilon: float = 1e-3,
    knn_k: int = 10,
    density_sample: float = 0.85,
):
    """兼容旧接口的包装函数，直接调用 Query Inversion 实现。"""
    return calculate_knonw_h3_vith_Query_Inversion(
        full_h3_list=full_h3_list,
        data_management=data_management,
        resolution=resolution,
        cache_dir=cache_dir,
        epsilon=epsilon,
        knn_k=knn_k,
        density_sample=density_sample,
        rho_epsilon=epsilon if epsilon > 0 else 1e-3,
    )


def calculate_known_h3_with_smoothing(
    full_h3_list, data_management, resolution, keep_ratio=0.5
):
    """
    使用“平滑/分配”策略计算已知 H3 单元格的密度值。

    此策略的核心思想是能量守恒的分配。它遍历每个 KNN 圆，并将该圆所代表的总点数（count），
    按照其几何形状与 H3 网格的相交面积比例，分配到各个相交的 H3 单元格中。
    这是一种平滑插值方法，最终生成的总密度约等于输入的总点数。

    Args:
        full_h3_list (list): 包含所有研究区域内 H3 单元格 ID 的列表。
        data_management: 数据管理对象，必须包含 'knn_result' 属性。
        resolution (int): H3 网格的分辨率。
        keep_ratio (float): 保留半径最小的 KNN 圆的比例，用于过滤噪声。

    Returns:
        dict: 一个字典，键是 H3 单元格 ID，值是根据平滑策略计算出的密度。
    """
    if not SHAPELY_AVAILABLE:
        print("警告: Shapely 库不可用。无法执行基于几何的平滑计算。将返回空字典。")
        return {}

    if not hasattr(data_management, "knn_result") or not data_management.knn_result:
        print("警告: 'data_management.knn_result' 未找到或为空。将返回空字典。")
        return {}
    assert Point is not None and Polygon is not None
    # 1. 预计算所有 H3 网格的多边形
    print("正在预计算 H3 网格的几何信息...")
    hex_polygons = {
        h: Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(h)])
        for h in full_h3_list
    }

    known_h3_values_dict = {}

    # 2. 如果用户指定，则筛选要使用的 KNN 圆
    radii = [r for (_cx, _cy, r, _count, _p) in data_management.knn_result]
    threshold = (
        np.quantile(radii, keep_ratio) if radii and 0.0 < keep_ratio < 1.0 else None
    )

    # 3. 遍历所有（或筛选后的）KNN 查询圆
    print("正在为每个网格计算平滑密度...")
    used_circles = 0
    for cx, cy, radius, count, _points in tqdm(data_management.knn_result):
        if threshold is not None and radius > threshold:
            continue

        try:
            circle = Point(cx, cy).buffer(radius, resolution=64)
            circle_area = circle.area if circle.area > 0 else 1.0
        except Exception:
            continue

        used_circles += 1

        # 4. 遍历所有 H3 网格，进行面积分配
        for h, poly in hex_polygons.items():
            if not poly.intersects(circle):
                continue

            inter = poly.intersection(circle)
            if not inter.is_empty:
                intersection_area = inter.area
                # 按相交面积占圆总面积的比例来分配点的数量
                contributed = float(count) * (intersection_area / circle_area)
                known_h3_values_dict[h] = known_h3_values_dict.get(h, 0.0) + contributed

    print(
        f"平滑策略计算完成。使用了 {used_circles} / {len(data_management.knn_result)} 个 KNN 圆。"
    )
    print(f"生成了 {len(known_h3_values_dict)} 个具有密度的 H3 单元格。")
    return known_h3_values_dict


def generate_data_from_taxi(
    data_management,
    resolution=8,
    keep_ratio=0.5,
    strategy="amplification",
    cache_dir: str = "",
    query_mode="random",
    epsilon: float = -1,
    knn_k: int = 10,
    density_sample: float = 0.85,
):
    """
    使用 h3.polyfill 从出租车数据生成 H3 网格数据。
    此版本为 h3-py v4.0+ 设计。
    """
    # 1. 获取边界范围 (这部分不变)
    inf_lats, inf_lngs = (
        data_management.inf_data["latitude"].values,
        data_management.inf_data["longitude"].values,
    )
    min_lat, max_lat = np.min(inf_lats), np.max(inf_lats)
    min_lng, max_lng = np.min(inf_lngs), np.max(inf_lngs)
    padding = 0

    # 2. 【核心修改】使用 h3.polyfill 定义研究区域
    # 注意：GeoJSON 标准坐标顺序是 [经度(lng), 纬度(lat)]。
    bbox_coordinates = [
        [min_lat - padding, min_lng - padding],  # 左下角 [lat, lng]
        [max_lat + padding, min_lng - padding],  # 左上角 [lat, lng]
        [max_lat + padding, max_lng + padding],  # 右上角 [lat, lng]
        [min_lat - padding, max_lng + padding],  # 右下角 [lat, lng]
    ]
    bbox_tuples = [tuple(coord) for coord in bbox_coordinates]
    # 然后，用 h3.LatLngPoly 类来创建 H3 库认可的多边形对象
    h3_polygon = h3.LatLngPoly(outer=bbox_tuples)
    # 使用 h3.polyfill 获取所有覆盖该区域的 H3 单元格集合。
    # geo_json_conformant=True 确保函数按 [lng, lat] 顺序解析坐标。
    h3_grid_indices_set = h3.polygon_to_cells(h3shape=h3_polygon, res=resolution)

    full_h3_list = list(h3_grid_indices_set)
    print(
        f"Total H3 cells in defined bbox (resolution {resolution}): {len(full_h3_list)}"
    )

    # 3. 填充真实数据
    # 创建一个从 H3 索引到计数的字典，方便快速查找
    ground_truth_full_h3_dict = {h: 0 for h in full_h3_list}
    h3_lookup_set = set(full_h3_list)  # 使用 set 以获得 O(1) 的平均查找时间

    for lat, lng in zip(inf_lats, inf_lngs):
        h_idx = h3.latlng_to_cell(lat, lng, resolution)
        if h_idx in h3_lookup_set:
            ground_truth_full_h3_dict[h_idx] += 1

    # 如果 shapely 可用，并且 data_management.knn_result 可用，则进行基于相交面积的插值分配
    known_h3_values_dict = {}
    if (
        SHAPELY_AVAILABLE
        and hasattr(data_management, "knn_result")
        and data_management.knn_result
        and strategy == "smooth"
    ):
        # 静态分析器友好的断言，确保下面使用 Polygon/Point 不会是 None
        assert Point is not None and Polygon is not None
        # 预先构建每个 H3 单元的多边形对象和面积
        hex_polygons = {}
        hex_areas = {}
        for h in full_h3_list:
            boundary = h3.cell_to_boundary(h)
            # h3.cell_to_boundary 返回 [(lat,lng), ...]，shapely 需要 (lng, lat)
            poly = Polygon([(lng, lat) for lat, lng in boundary])
            hex_polygons[h] = poly
            hex_areas[h] = poly.area

        # 如果用户指定仅保留部分小半径圆，则先计算半径阈值并筛选
        # keep_ratio 表示要保留最小半径的比例，例如 0.5 表示仅保留半径处于下 50% 的圆
        radii = [r for (_cx, _cy, r, _count, _p) in data_management.knn_result]
        if len(radii) > 0 and 0.0 < keep_ratio < 1.0:
            threshold = np.quantile(radii, keep_ratio)
        else:
            threshold = None
        used_circles = 0

        # 处理每个 KNN 圆 (cx, cy, radius, count, points_list)
        # 注意：Toolbox.cal_knn 中 radius 单位是经纬度差（非米），并且返回的 knn_result 中第4项为 count
        for cx, cy, radius, count, _points in data_management.knn_result:
            # 如果设定阈值，跳过半径较大的圆
            if threshold is not None and radius > threshold:
                continue
            try:
                circle = Point(cx, cy).buffer(radius, resolution=64)
            except Exception:
                # 如果 buffer 失败，跳过此圆
                continue
            used_circles += 1
            # 找到与此圆相交的 H3 单元
            for h, poly in hex_polygons.items():
                # 快速判断是否相交
                if not poly.intersects(circle):
                    continue
                inter = poly.intersection(circle)
                if not inter.is_empty:
                    Ai = inter.area
                    # 将当前圆贡献的点按相交面积与圆覆盖面积比例分配到该 H3 单元
                    # 圆面积近似为 circle.area
                    circle_area = circle.area if circle.area > 0 else 1.0
                    contributed = float(count) * (Ai / circle_area)
                    known_h3_values_dict[h] = (
                        known_h3_values_dict.get(h, 0.0) + contributed
                    )
        # 最后对每个单元进行均一化/四舍五入为整数点数（可保留小数，后续模型支持浮点密度）
        print(
            f"Using {used_circles} / {len(data_management.knn_result)} KNN circles after applying keep_ratio={keep_ratio}"
        )
        # 如果你希望采用原始描述的“每个交叉圆先计算 K_i*S2/S1 然后求平均”的方法，我可以修改此处实现。
    elif strategy == "amplification":
        known_h3_values_dict = calculate_known_h3_with_amplification(
            full_h3_list=full_h3_list,
            data_management=data_management,
            resolution=resolution,
            cache_dir=cache_dir,
            epsilon=epsilon,
            knn_k=knn_k,
            density_sample=density_sample,
        )
        if not known_h3_values_dict:
            print("增值策略未生成任何已知密度，可能是因为数据或环境问题。")
    else:
        # 回退到原先的按点直接映射的简单实现
        if not SHAPELY_AVAILABLE:
            print(
                "Warning: shapely not available, falling back to simple H3 assignment for knn_points."
            )
        if hasattr(data_management, "knn_points") and data_management.knn_points:
            for p in data_management.knn_points:
                # p[0] 是经度, p[1] 是纬度
                h_idx = h3.latlng_to_cell(p[1], p[0], resolution)
                # 现在 h3_lookup_set 是完整的，这个判断不会再错误地丢弃数据
                if h_idx in h3_lookup_set:
                    known_h3_values_dict[h_idx] = known_h3_values_dict.get(h_idx, 0) + 1

    print(f"Number of H3 cells with known values: {len(known_h3_values_dict)}")

    return full_h3_list, known_h3_values_dict, ground_truth_full_h3_dict


# 常量：1度纬度约等于多少米
METERS_PER_DEGREE_LAT = 111132.0
H3_AVG_EDGE_LENGTH_M = {
    0: 1107712.591,
    1: 418676.005,
    2: 158244.656,
    3: 59810.855,
    4: 22606.379,
    5: 8544.408,
    6: 3229.482,
    7: 1220.629,
    8: 461.352,
    9: 174.389,
    10: 65.918,
    11: 24.910,
    12: 9.415,
    13: 3.559,
    14: 1.345,
    15: 0.508,
}


def generate_points_from_density(
    density_dict, num_points: int = 10000, density_sample: float = 0.75
) -> np.ndarray:
    """
    根据 H3 密度字典生成点，一半点根据密度采样，另一半点在网格上随机采样。
    抖动范围(epsilon)自适应于 H3 单元格大小。
    返回格式为 [经度, 纬度]。

    :param density_dict: 字典，键为 H3 单元格 ID，值为密度。
    :param num_points: 希望生成的总点数。
    :return: 一个 Numpy 数组，每行为 [经度, 纬度]。
    """
    if not density_dict or num_points == 0:
        return np.empty((0, 2))

    cells = list(density_dict.keys())
    densities = np.array(list(density_dict.values()))

    total_density = np.sum(densities)
    if total_density == 0:
        # 如果总密度为0，无法进行概率采样，直接返回空结果
        print("警告: 总密度为0，无法生成点。")
        return np.empty((0, 2))

    # --- 1. 计算两种采样方法的点数 ---
    # 75% 的点用于基于密度的采样
    num_density_points = int(num_points * density_sample)
    # 另外 25% (或奇数时的剩余部分) 的点用于均匀随机采样
    num_random_points = num_points - num_density_points

    print(
        f"总点数: {num_points} (密度采样: {num_density_points}, 随机采样: {num_random_points})"
    )

    # --- 2. 实现基于密度的采样 ---
    probabilities = densities / total_density
    chosen_density_cells = np.random.choice(
        cells, size=num_density_points, replace=True, p=probabilities
    )

    # --- 3. 实现均匀随机采样 ---
    # 直接在所有单元格列表上进行选择，不使用概率 p，实现均匀采样
    chosen_random_cells = np.random.choice(cells, size=num_random_points, replace=True)

    # --- 4. 计算自适应的抖动范围 (epsilon)，逻辑不变 ---
    first_cell = cells[0]
    resolution = h3.get_resolution(first_cell)
    edge_len_meters = H3_AVG_EDGE_LENGTH_M[resolution]
    epsilon = (edge_len_meters / METERS_PER_DEGREE_LAT) * 0.999
    print(
        f"H3 分辨率为 {resolution}, 自动计算的抖动范围 (epsilon) 为: {epsilon:.6f} 度"
    )

    # --- 5. 合并选择的单元格并生成最终坐标点 ---
    all_chosen_cells = np.concatenate((chosen_density_cells, chosen_random_cells))

    points = []
    # 统一对所有选出的单元格进行处理，代码更简洁
    for h in all_chosen_cells:
        lat, lng = h3.cell_to_latlng(h)

        # 添加抖动
        jittered_lat = lat + np.random.uniform(-epsilon, epsilon)
        jittered_lng = lng + np.random.uniform(-epsilon, epsilon)

        points.append((jittered_lng, jittered_lat))

    return np.array(points)


import hashlib


def plot_h3_hexagons(hex_counts, title, save_path, show=False):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.collections import PatchCollection

    if not hex_counts:
        print(f"No data to plot for {title}. Skipping.")
        return
    valid_counts = {k: v for k, v in hex_counts.items() if v is not None and v > 0}
    if not valid_counts:
        print(f"No valid data to plot for {title}. Skipping.")
        return
    max_val, min_val = max(valid_counts.values()), min(valid_counts.values())
    fig, ax = plt.subplots(figsize=(12, 10))
    patches, colors = [], []
    for h3_index, count in valid_counts.items():
        try:
            boundary = h3.cell_to_boundary(h3_index)
            polygon = Polygon(
                [(lng, lat) for lat, lng in boundary], closed=True
            )  # h3 返回 (lat,lng), Polygon 要 (lng,lat)
            patches.append(polygon)
            colors.append(float(count))
        except Exception as e:
            print(f"Error processing H3 {h3_index}: {e}")
    if not patches:
        return
    collection = PatchCollection(
        patches, cmap="viridis", edgecolor="k", linewidth=0.2, alpha=0.8
    )
    collection.set_array(np.array(colors))
    collection.set_clim((min_val, max_val))
    ax.add_collection(collection)
    ax.autoscale_view()
    ax.set_aspect("equal")
    plt.colorbar(collection, ax=ax, label="Count")
    plt.title(title)
    plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"✅ Map saved as {save_path}")


def calculate_initial_densities(
    data_management,
    resolution=8,
    bounds=None,
    points_to_generate=10000,
    neighbor_layers=2,
    keep_ratio=0.25,
    density_sample=0.75,
    cache_dir="./density_cache",
    strategy="amplification",
    epochs=100,
    epsilon=-1,
    knn_k=10,
):
    import os
    import numpy as np

    # 1. 构造唯一缓存文件名
    os.makedirs(cache_dir, exist_ok=True)
    param_str = f"res{resolution}_nl{neighbor_layers}_kr{keep_ratio}_kk{knn_k}_ds{density_sample}_rt{data_management.knn_query_ratio}_qm{data_management.query_mode}_epochs{epochs}"
    if strategy == "amplification":
        param_str += "_amp"
    elif strategy == "smooth":
        pass
    param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
    cache_file = os.path.join(cache_dir, f"initpts_{param_str}_{param_hash}.npy")
    print(f"缓存文件路径: {cache_file}")
    # 2. 检查缓存
    if os.path.exists(cache_file):
        print(f"加载缓存: {cache_file}")
        return np.load(cache_file)

    # ...existing code...
    if data_management is None:
        print(
            "Error: DataManagement is not available. Cannot calculate initial densities."
        )
        return None
    device = "cuda"
    # 获取所有H3单元格
    full_h3_list, known_h3_dict, ground_truth_h3_dict = generate_data_from_taxi(
        data_management,
        resolution=resolution,
        keep_ratio=keep_ratio,
        strategy=strategy,
        cache_dir=cache_dir,
        query_mode=data_management.query_mode,
        epsilon=epsilon,
        knn_k=knn_k,
        density_sample=density_sample,
    )
    plot_h3_hexagons(
        hex_counts=known_h3_dict,
        title=f"h3 hex after {strategy}",
        save_path=os.path.join(cache_dir, f"{param_str}_pre.png"),
        show=False,
    )
    if not full_h3_list:
        print("Error: No valid H3 cells found.")
        return None

    h3_train_list = list(known_h3_dict.keys())
    MAX_NEIGHBORS = min(1500, 6 ** (int(neighbor_layers)), len(known_h3_dict))
    # 训练阶段使用动态可见邻居构建，避免 mask 信息泄漏
    neighbors_data = None

    # 调用 train_model
    model = train_model(
        h3_train_list,
        known_h3_dict,
        neighbors_data,
        num_epochs=epochs,
        lr=1e-3,
        batch_per_epoch=20,
        mask_ratio=0.25,
        k=neighbor_layers,
        max_neighbors=MAX_NEIGHBORS,
        device=device,
    )

    # 调用 predict_missing_values
    predicted_full_map_dict = predict_missing_values(
        full_h3_list,
        known_h3_dict,
        model,
        k=neighbor_layers,
        max_neighbors=MAX_NEIGHBORS,
        device=device,
    )

    plot_h3_hexagons(
        hex_counts=predicted_full_map_dict,
        title=f"h3 hex after MLP",
        save_path=os.path.join(cache_dir, f"{param_str}_pafter.png"),
        show=False,
    )
    print(f"{os.environ['CUDA_VISIBLE_DEVICES']=}")
    ## 这里得到的 predicted_full_map_dict 是一个字典，键是 H3 索引，值是预测的密度值，我们先对这个数据进行归一化
    total_density = sum(predicted_full_map_dict.values())
    normalized_density_dict = {}
    if total_density == 0:
        print("Warning: Total predicted density is zero. Cannot normalize.")
        normalized_density_dict = {h: 0 for h in predicted_full_map_dict}
    else:
        normalized_density_dict = {
            h: val / total_density for h, val in predicted_full_map_dict.items()
        }
    # 然后根据归一化后的密度生成点
    normalized_density_dict.update(
        {h: 0 for h in full_h3_list if h not in normalized_density_dict}
    )
    print(len(normalized_density_dict))
    generated_points = generate_points_from_density(
        normalized_density_dict,
        num_points=points_to_generate,
        density_sample=density_sample,
    )

    # 3. 保存缓存
    # np.save(cache_file, generated_points)
    print(f"已保存缓存: {cache_file}")
    return generated_points


if __name__ == "__main__":
    pass
