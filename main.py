# main.py
import os
import subprocess


def select_gpus():
    # 获取显卡信息
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        text=True,
    )
    free_memory = [int(x) for x in result.stdout.strip().split("\n")]

    # 按显存从大到小排序，获取显卡索引
    sorted_indices = sorted(
        range(len(free_memory)), key=lambda i: free_memory[i], reverse=True
    )

    # 选择显存最多的第二张卡（可以根据需求调整数量）
    selected_gpus = sorted_indices[1:2]
    selected_memory = [free_memory[i] for i in selected_gpus]

    # 输出选择的显卡及其剩余显存
    print("Selected GPUs:", selected_gpus)
    print("Free memory on selected GPUs:", selected_memory)

    # 设置环境变量
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))


# 调用函数选择显卡
select_gpus()
import torch
import pandas as pd
import numpy as np
import sys
import shutil

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.Toolbox import DataManagement
from src.InverseMethods.GenerativeRefiner import (
    BaseGenerativeRefiner,
    GenerativeRefiner,
    LocalConsistencyRefiner,
    EmptySpaceRefiner,
    TVRegularizedRefiner,
    WDistanceRefiner,
    ExactWDistanceRefiner,
    WDistanceRefinerCPUPlan,
    WDistanceRefinerGPU,
    WDistanceRefinerGPUWithTV,
)

from src.InverseMethods.WdistanceKNN import (
    WDistanceRefinerKNNExtended,
    WDistanceRefinerKNN,
)

from src.InverseMethods.AdvancedDensityInverter import AdvancedDensityInverter

from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error

from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon

from typing import List, Tuple, Dict, Union
from src.Init_utils.idw_grid_init import Bounds, KnnResult, Point

from scipy.spatial import distance_matrix
from scipy.optimize import linprog
import time
from multiprocessing import Process, Queue


config = {
    "data": {
        "inf_path": "./taxi_data/jinyin_1mins.dt",
        "aux_path": "./taxi_data/qihua_1mins.dt",
    },
    "model": {
        "type": "KNNExtenedRefiner",
        "influence_reg": 0.1,
        "influence_factor": 1.0,
        "lambda_reg": 0.1,
        "residual_mode": True,
        "penalty_C": 1.0,
        "empty_penalty": 10.0,
        "lambda_tv": 0.1,
    },
    "initialization": {
        "mode": "mlp-attention",
        "params": {
            "strategy": "amplification",
            "neighbor_layers": 6,
            "h3_resolution": 8,
            "keep_ratio": 0.10,
            "density_sample": 0.75,
            "jitter_scale": 0.001,
            "mlp_epochs": 100,
        },
    },
    "training": {
        "learning_rate": 0.001,
        "epochs": 2000,
        "phase1_epochs_ratio": 0.5,
    },
    "environment": {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    },
    "evaluation": {
        "data_source": "BeiJing",
        "grid_shape": (100, 100),
        "query_ratio": 0.1,
        "knn_k": 10,
        "batch_size": 32,
        "data_origin": "beijing_taxi",
    },
}

config_text = {
    "data": {
        "inf_path": "要攻击的参与方的数据路径",
        "aux_path": "另一个边缘参与方",
    },
    "model": {
        "type": "选用的模型方法",
        "lambda_reg": "正则化参数，有些方法需要，用于控制密度图的平滑性",
        "residual_mode": "是否使用残差模式",
        "penalty_C": "惩罚项的权重参数，仅在TV-empty和W距离模型中使用",
        "empty_penalty": "当生成点数为0时的惩罚权重，仅在W距离模型中使用",
        "lambda_tv": "仅在WDistanceRefinerGPUWithTV中使用，用于控制生成点的平滑性",
    },
    "training": {
        "learning_rate": "学习率的设置",
        "epochs": "总轮次",
        "phase1_epochs_ratio": "阶段1的训练轮数占总轮数的比例，这一项并非必须，部分模型的损失函数在两阶段不发生变化",
    },
    "initialization": {
        "mode": "选用的初始化方法",
        "params": {
            "strategy": "密度估计策略，可选amplification或者smooth",
            "neighbor_layers": "邻居层数（H3网格的邻居层）",
            "h3_resolution": "H3网格分辨率",
            "keep_ratio": "对前百分之多少的KNN查询圆使用平滑插值",
            "density_sample": "密度采样比例",
            "jitter_scale": "生成点的抖动程度",
            "mlp_epochs": "仅在mlp-attention初始化方法中使用，MLP训练的轮数",
        },
        "epsilon": -1,
    },
    "evaluation": {
        "grid_shape": "用于最终密度图评估的网格形状",
        "query_ratio": "KNN查询的比例，该比率影响总KNN查询的个数",
        "knn_k": "多方KNN查询返回点的总数",
        "batch_size": "每次训练迭代中使用的样本数量",
    },
}


def chamfer_for_eval(set1, set2):
    set1 = set1.float()
    set2 = set2.float()
    set1_expanded = set1.unsqueeze(1)
    set2_expanded = set2.unsqueeze(0)
    distances_sq = torch.sum((set1_expanded - set2_expanded) ** 2, dim=2)
    min_dist_sq_s1_to_s2, _ = torch.min(distances_sq, dim=1)
    min_dist_sq_s2_to_s1, _ = torch.min(distances_sq, dim=0)
    cd_s1_to_s2 = torch.mean(min_dist_sq_s1_to_s2)
    cd_s2_to_s1 = torch.mean(min_dist_sq_s2_to_s1)
    return cd_s1_to_s2 + cd_s2_to_s1


def _calculate_exact_emd(queue, cloud_true, cloud_reconstructed):
    try:
        dist_matrix = distance_matrix(cloud_true, cloud_reconstructed)
        n, m = dist_matrix.shape
        c = dist_matrix.flatten()
        A_eq = []
        for i in range(n):
            row = np.zeros(n * m)
            row[i * m : (i + 1) * m] = 1
            A_eq.append(row)
        for j in range(m):
            col = np.zeros(n * m)
            col[j::m] = 1
            A_eq.append(col)
        b_eq = np.concatenate([np.full(n, 1 / n), np.full(m, 1 / m)])
        A_eq = np.array(A_eq)
        bounds = [(0, None) for _ in range(n * m)]
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            queue.put(res.fun)
        else:
            queue.put(f"Solver failed: {res.message}")
    except Exception as e:
        queue.put(f"Exception: {e}")


def calculate_point_cloud_metrics(cloud_true, cloud_reconstructed):
    print("\n--- 点云层级指标评估 ---")
    cloud1_t = torch.tensor(cloud_true, dtype=torch.float32).unsqueeze(0)
    cloud2_t = torch.tensor(cloud_reconstructed, dtype=torch.float32).unsqueeze(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cloud1_t = cloud1_t.to(device)
    cloud2_t = cloud2_t.to(device)
    loss_chamfer = chamfer_for_eval(cloud1_t.cpu(), cloud2_t.cpu())
    metrics = {"ChamferDistance": loss_chamfer.item()}
    print(f"Chamfer Distance: {metrics['ChamferDistance']}")

    try:
        import ot

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cloud1 = torch.from_numpy(cloud_true.astype(np.float32)).to(device)
        cloud2 = torch.from_numpy(cloud_reconstructed.astype(np.float32)).to(device)
        n, m = cloud1.shape[0], cloud2.shape[0]
        a = torch.full((n,), 1 / n, dtype=torch.float32, device=device)
        b = torch.full((m,), 1 / m, dtype=torch.float32, device=device)
        M = ot.dist(cloud1, cloud2)
        reg = 0.05
        emd_approx_tensor = ot.sinkhorn2(a, b, M, reg=reg)
        if isinstance(emd_approx_tensor, tuple):
            emd_approx = emd_approx_tensor[0].item()
        else:
            emd_approx = emd_approx_tensor.item()
        metrics["WassersteinDistance_Approx(Sinkhorn)"] = emd_approx
        print(f"Wasserstein Distance (近似, Sinkhorn, device='{device}'): {emd_approx}")
    except ImportError:
        print("计算 Wasserstein Distance (近似) 时出错: 未安装 'pot' 或 'torch' 库。")
    except Exception as e:
        print(f"计算 Wasserstein Distance (近似) 时发生未知错误: {e}")

    return metrics


def calculate_metrics(map1, map2):
    if map1.shape != map2.shape:
        raise ValueError("输入的密度图维度不匹配")

    def normalize_for_image_metrics(m):
        m_max = m.max()
        if m_max == 0:
            return m.astype(np.uint8)
        return (m / m_max * 255).astype(np.uint8)

    map1_norm_img, map2_norm_img = (
        normalize_for_image_metrics(map1),
        normalize_for_image_metrics(map2),
    )
    rmse = np.sqrt(mean_squared_error(map1_norm_img, map2_norm_img))
    psnr_val = psnr(map1_norm_img, map2_norm_img, data_range=255)
    ssim_val = ssim(map1_norm_img, map2_norm_img, data_range=255)

    map1_flat = map1.flatten()
    map2_flat = map2.flatten()
    epsilon = 1e-10
    map1_dist = map1_flat + epsilon
    map2_dist = map2_flat + epsilon
    map1_dist /= map1_dist.sum()
    map2_dist /= map2_dist.sum()
    js_dist = jensenshannon(map1_dist, map2_dist)
    js_divergence = js_dist**2
    w_dist = wasserstein_distance(
        np.arange(len(map1_dist)),
        np.arange(len(map2_dist)),
        u_weights=map1_dist,
        v_weights=map2_dist,
    )

    return {
        "RMSE": rmse,
        "PSNR": psnr_val,
        "SSIM": ssim_val,
        "JS Divergence": js_divergence,
        "Wasserstein Distance": w_dist,
    }


def convert_to_grid_and_eval(cloud_true, cloud_reconstructed, grid_shape, bounds):
    print("\n--- 密度图层级指标评估 (用于和方法一对比) ---")
    lat_bounds, lon_bounds = bounds["lat_bounds"], bounds["lon_bounds"]
    map_true, _, _ = np.histogram2d(
        cloud_true[:, 1],
        cloud_true[:, 0],
        bins=grid_shape,
        range=[lat_bounds, lon_bounds],
    )
    map_reconstructed, _, _ = np.histogram2d(
        cloud_reconstructed[:, 1],
        cloud_reconstructed[:, 0],
        bins=grid_shape,
        range=[lat_bounds, lon_bounds],
    )
    metrics = calculate_metrics(map_true, map_reconstructed)
    print(metrics)
    return metrics


def plot_point_clouds(
    original_points, reconstructed_points, baseline_points, bounds, output_path=None
):
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharex=True, sharey=True)
    lon_bounds, lat_bounds = bounds["lon_bounds"], bounds["lat_bounds"]
    axes[0].scatter(original_points[:, 0], original_points[:, 1], s=1, alpha=0.5)
    axes[0].set_title("Ground Truth")
    axes[0].set_xlim(lon_bounds)
    axes[0].set_ylim(lat_bounds)
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[1].scatter(
        baseline_points[:, 0], baseline_points[:, 1], s=1, alpha=0.5, c="orange"
    )
    axes[1].set_title("Leaked Points Baseline")
    axes[1].set_xlabel("Longitude")
    axes[2].scatter(
        reconstructed_points[:, 0],
        reconstructed_points[:, 1],
        s=1,
        alpha=0.5,
        c="green",
    )
    axes[2].set_title("Reconstructed Points (Generative)")
    axes[2].set_xlabel("Longitude")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300)
        print(f"点云对比图已保存至: {output_path}")
    plt.show()


def generate_points_from_density(
    density_map: np.ndarray,
    bounds: Dict[str, Tuple[float, float]],
    num_total_points: int,
) -> np.ndarray:
    print(f"正在根据密度先验生成 {num_total_points} 个初始点...")
    prob_dist = density_map / density_map.sum()
    n_rows, n_cols = density_map.shape
    lon_min, lon_max = bounds["lon_bounds"]
    lat_min, lat_max = bounds["lat_bounds"]
    points_per_cell = np.random.multinomial(num_total_points, prob_dist.flatten())
    initial_points = []
    cell_width = (lon_max - lon_min) / n_cols
    cell_height = (lat_max - lat_min) / n_rows
    for i, num_points in enumerate(points_per_cell):
        if num_points > 0:
            row_idx = i // n_cols
            col_idx = i % n_cols
            cell_lon_min = lon_min + col_idx * cell_width
            cell_lat_min = lat_min + row_idx * cell_height
            lon_p = np.random.uniform(
                low=cell_lon_min, high=cell_lon_min + cell_width, size=num_points
            )
            lat_p = np.random.uniform(
                low=cell_lat_min, high=cell_lat_min + cell_height, size=num_points
            )
            initial_points.append(np.vstack([lon_p, lat_p]).T)
    if len(initial_points) == 0:
        return np.zeros((0, 2))
    return np.concatenate(initial_points, axis=0)


def idw_init(
    formatted_query_results: List[KnnResult],
    num_points: int,
    bounds: Bounds,
    grid_size: int = 100,
) -> np.ndarray:
    from src.Init_utils.idw_grid_init import generate_idw_density_grid

    density_map = generate_idw_density_grid(formatted_query_results, grid_size, bounds)
    flipped_grid = np.flipud(density_map)
    init_points = generate_points_from_density(flipped_grid, bounds, num_points)
    return init_points


def simple_query_init(formatted_query_results, num_points, bounds, jitter_scale=0.001):
    pts = []
    lon_min, lon_max = bounds["lon_bounds"]
    lat_min, lat_max = bounds["lat_bounds"]
    remain = num_points - len(pts)
    uni_lon = np.random.uniform(lon_min, lon_max, size=remain)
    uni_lat = np.random.uniform(lat_min, lat_max, size=remain)
    pts.extend(np.vstack([uni_lon, uni_lat]).T)
    return np.vstack(pts)


def get_init_details(INIT_MODE):
    ans = ""
    if INIT_MODE.startswith("mlp-attention"):
        mlp_params = config.get("initialization", {}).get("params", {})
        for key in mlp_params:
            if key not in ["strategy", "jitter_scale"]:
                tmp = key + "_" + str(mlp_params[key])
                ans += tmp + "_"
    return ans


def save_config_outputs(
    output_dir: str, config: dict, config_text: dict, timestamp: str = ""
):
    """Save config and human-readable config_text into the experiment output directory.

    This writes three files:
      - config.json: machine-readable config
      - config_text.json: human-help strings for each config field
      - used_config.txt: a compact human readable summary that can be pasted into scripts

    The function is idempotent and will create `output_dir` if necessary.
    """
    from datetime import datetime
    import json

    os.makedirs(output_dir, exist_ok=True)
    import pytz

    ts = timestamp or datetime.now(pytz.timezone("Asia/Shanghai")).strftime(
        "%Y%m%d_%H_%M_%S"
    )
    # write JSON files
    cfg_path = os.path.join(output_dir, f"config_{ts}.json")
    cfg_text_path = os.path.join(output_dir, f"config_text_{ts}.json")
    with open(cfg_path, "w", encoding="utf-8") as cf:
        json.dump(config, cf, indent=2, ensure_ascii=False)
    with open(cfg_text_path, "w", encoding="utf-8") as ctf:
        json.dump(config_text, ctf, indent=2, ensure_ascii=False)

    # write a simple used_config.txt for quick reproducibility
    used_path = os.path.join(output_dir, f"used_config_{ts}.txt")
    with open(used_path, "w", encoding="utf-8") as uf:
        uf.write("# Reproducible config summary\n")

        def _write_dict(d, prefix=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    uf.write(f"{prefix}{k}:\n")
                    _write_dict(v, prefix + "  ")
                else:
                    uf.write(f"{prefix}{k}: {v}\n")

        _write_dict(config)
        uf.write("\n# Config explanations (config_text):\n")

        def _write_text(d, prefix=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    uf.write(f"{prefix}{k}:\n")
                    _write_text(v, prefix + "  ")
                else:
                    uf.write(f"{prefix}{k}: {v}\n")

        _write_text(config_text)
    print(f"已保存配置文件到: {cfg_path}, {cfg_text_path}, {used_path}")


def deep_update(d: dict, u: dict):
    """Recursively update dict d with values from u (in-place)."""
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
            print(f"{k}的值被修改为{v}")
    return d


def main(cmd_config_path: str = "", cmd_config_text_path: str = ""):
    # allow overriding module-level config/config_text with external json files
    import json as _json

    global config, config_text
    if cmd_config_path:
        try:
            with open(cmd_config_path, "r", encoding="utf-8") as _f:
                loaded = _json.load(_f)
            deep_update(config, loaded)
            print(f"已从 '{cmd_config_path}' 加载并合并 config。")
        except Exception as e:
            print(f"警告: 无法加载 config 文件 '{cmd_config_path}': {e}")
    if cmd_config_text_path:
        try:
            with open(cmd_config_text_path, "r", encoding="utf-8") as _f:
                loaded_text = _json.load(_f)
            deep_update(config_text, loaded_text)
            print(f"已从 '{cmd_config_text_path}' 加载并合并 config_text。")
        except Exception as e:
            print(f"警告: 无法加载 config_text 文件 '{cmd_config_text_path}': {e}")

    inf_path = config.get("data", {}).get("inf_path")
    aux_path = config.get("data", {}).get("aux_path")
    if not inf_path or not aux_path:
        print("错误: 请在 config['data'] 中设置 'inf_path' 和 'aux_path'.")
        return
    if not os.path.exists(inf_path) or not os.path.exists(aux_path):
        print(f"错误: 找不到数据文件: {inf_path} 或 {aux_path}。")
        return

    KNN_K_PARAM = config.get("evaluation", {}).get("knn_k", 10)
    QUERY_RATIO = config.get("evaluation", {}).get("query_ratio", 0.1)
    QUERY_MODE = config.get("evaluation", {}).get("query_mode", "random")
    BATCH_SIZE = config.get("evaluation", {}).get("batch_size", 32)
    LAMBDA_REG = config.get("model", {}).get("lambda_reg", 0.1)

    LEARNING_RATE = config.get("training", {}).get("learning_rate", 0.001)
    EPOCHS = config.get("training", {}).get("epochs", 2000)
    phase1_ratio = config.get("training", {}).get("phase1_epochs_ratio", 0.5)
    phase1_epochs = max(1, int(EPOCHS * phase1_ratio))

    DEVICE = config.get("environment", {}).get(
        "device", ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    print(f"将使用设备: {DEVICE}")

    GRID_SHAPE = config.get("evaluation", {}).get("grid_shape", (100, 100))
    INIT_MODE = config.get("initialization", {}).get("mode", "random")
    MODEL_TYPE = config.get("model", {}).get("type", "WDistanceRefinerGPU")
    RESIDUAL_MODE = config.get("model", {}).get("residual_mode", True)
    penalty_C = config.get("model", {}).get("penalty_C", 1.0)
    JITTER_SCALE = (
        config.get("initialization", {}).get("params", {}).get("jitter_scale", 0.001)
    )

    mlp_params = config.get("initialization", {}).get("params", {})

    tmp_name = ("res" if RESIDUAL_MODE else "no_res") + f"_{EPOCHS}_{phase1_epochs}"
    model_params = config.get("model", {})
    model_details = ""
    for key in model_params:
        if key not in [
            "type",
            "residual_mode",
            "penalty_C",
            "lambda_tv",
            "influence_reg",
            "influence_factor",
        ]:
            tmp = key + "_" + str(model_params[key])
            model_details += tmp + "_"
    init_details = get_init_details(INIT_MODE=INIT_MODE)
    DATA_SOURCE = config.get("evaluation", {}).get("data_source", "BeiJing")
    EPSILON = config.get("initialization", {}).get("epsilon", -1)

    OUTPUT_DIR_VIS = os.path.join(
        f"results_generative_Source{DATA_SOURCE}",
        f"Qmode{QUERY_MODE}_Qratio{QUERY_RATIO}_QK{KNN_K_PARAM}",
        f"{MODEL_TYPE}_{model_details}_Batch{BATCH_SIZE}",
        f"{INIT_MODE}{init_details}{EPSILON}",
        tmp_name,
    )
    PRINT_EVERY = 200

    if (
        DATA_SOURCE == "BeiJing"
        or DATA_SOURCE == "BeiJing-8"
        or DATA_SOURCE == "BeiJing-8-var-k"
        or DATA_SOURCE == "BeiJing-8-Ablation"
    ):
        inf_path = "./taxi_data/jinyin_1mins.dt"
        aux_path = "./taxi_data/qihua_1mins.dt"
    elif DATA_SOURCE == "BeiJing-17":
        inf_path = "./taxi_data/jinyin_17_1mins.dt"
        aux_path = "./taxi_data/qihua_17_1mins.dt"
    elif DATA_SOURCE == "BeiJing-21":
        inf_path = "./taxi_data/jinyin_21_1mins.dt"
        aux_path = "./taxi_data/qihua_21_1mins.dt"
    elif DATA_SOURCE == "ChengDu-8":
        inf_path = "./taxi_data/vehicle_jinyin_8.dt"
        aux_path = "./taxi_data/vehicle_qihua_8.dt"
    elif DATA_SOURCE == "ChengDu-17":
        inf_path = "./taxi_data/vehicle_jinyin_17.dt"
        aux_path = "./taxi_data/vehicle_qihua_17.dt"
    elif DATA_SOURCE == "ChengDu-21":
        inf_path = "./taxi_data/vehicle_jinyin_21.dt"
        aux_path = "./taxi_data/vehicle_qihua_21.dt"

    print(f"正在加载数据: inf_path={inf_path}, aux_path={aux_path}")

    data_manager = DataManagement(
        aux_file_path=aux_path,
        inf_file_path=inf_path,
        knn_query_ratio=QUERY_RATIO,
        knn_k=KNN_K_PARAM,
        grid_size=2 / GRID_SHAPE[0],
        query_mode=QUERY_MODE,
        epsilon=EPSILON,
    )

    NUM_POINTS_TO_GENERATE = len(data_manager.inf_data)
    print(f"将生成 {NUM_POINTS_TO_GENERATE} 个点, 与真实数据点数一致。")

    raw_knn_result = data_manager.knn_result
    formatted_query_results = []
    for item in raw_knn_result:
        result_points = item[4]
        if len(result_points) > 0:
            query_point = (item[0], item[1])
            formatted_query_results.append((query_point, result_points))
    if not formatted_query_results:
        print("错误: 没有任何查询返回了至少一个目标点，无法运行。")
        return

    bounds = {
        "lon_bounds": (
            data_manager.inf_data["longitude"].min(),
            data_manager.inf_data["longitude"].max(),
        ),
        "lat_bounds": (
            data_manager.inf_data["latitude"].min(),
            data_manager.inf_data["latitude"].max(),
        ),
    }
    print(f"地理边界: 经度 {bounds['lon_bounds']}, 纬度 {bounds['lat_bounds']}")

    advanced_inverter = AdvancedDensityInverter(
        query_results=formatted_query_results,
        lat_bounds=bounds["lat_bounds"],
        lon_bounds=bounds["lon_bounds"],
        grid_shape=GRID_SHAPE,
    )

    import cvxpy as cp

    init_points = None
    INIT_POINT_Metrics = {}
    INIT_POINT_TIME = 0.0

    # 把ground_truth_points存储一下
    # gt_points = data_manager.inf_data[["longitude", "latitude"]].values
    # gt_points = np.array(gt_points)
    # np.save("0.1-BeiJing-ground-truth.npy", gt_points)
    # print("已保存真实点云数据到 '0.1-BeiJing-ground-truth.npy' 文件中。")
    # exit(0)
    #
    if INIT_MODE == "advanced":
        t0 = time.time()
        advanced_inverter.run(lambda_reg=LAMBDA_REG, solver=cp.MOSEK)
        density_map_prior = advanced_inverter.density_map
        init_points = generate_points_from_density(
            density_map_prior, bounds, NUM_POINTS_TO_GENERATE
        )
        INIT_POINT_TIME = time.time() - t0
        ground_truth_points = data_manager.inf_data[["longitude", "latitude"]].values
        point_cloud_metrics = calculate_point_cloud_metrics(
            ground_truth_points, init_points
        )
        t = convert_to_grid_and_eval(
            ground_truth_points, init_points, GRID_SHAPE, bounds
        )
        INIT_POINT_Metrics = point_cloud_metrics
        INIT_POINT_Metrics.update(t)
    elif INIT_MODE == "advanced-half":
        t0 = time.time()
        advanced_inverter.run(lambda_reg=LAMBDA_REG, solver=cp.MOSEK)
        density_map_prior = advanced_inverter.density_map
        init_points_half = generate_points_from_density(
            density_map_prior, bounds, NUM_POINTS_TO_GENERATE // 2
        )
        init_points_simple = simple_query_init(
            formatted_query_results,
            NUM_POINTS_TO_GENERATE - len(init_points_half),
            bounds,
            JITTER_SCALE,
        )
        init_points = np.vstack([init_points_half, init_points_simple])
        INIT_POINT_TIME = time.time() - t0
        ground_truth_points = data_manager.inf_data[["longitude", "latitude"]].values
        point_cloud_metrics = calculate_point_cloud_metrics(
            ground_truth_points, init_points
        )
        t = convert_to_grid_and_eval(
            ground_truth_points, init_points, GRID_SHAPE, bounds
        )
        INIT_POINT_Metrics = point_cloud_metrics
        INIT_POINT_Metrics.update(t)
    elif INIT_MODE == "simple":
        t0 = time.time()
        init_points = simple_query_init(
            formatted_query_results, NUM_POINTS_TO_GENERATE, bounds, JITTER_SCALE
        )
        INIT_POINT_TIME = time.time() - t0
    elif INIT_MODE == "idw":
        t0 = time.time()
        init_points = idw_init(
            formatted_query_results,
            NUM_POINTS_TO_GENERATE,
            bounds,
            grid_size=GRID_SHAPE[0],
        )
        INIT_POINT_TIME = time.time() - t0
        ground_truth_points = data_manager.inf_data[["longitude", "latitude"]].values
        point_cloud_metrics = calculate_point_cloud_metrics(
            ground_truth_points, init_points
        )
        t = convert_to_grid_and_eval(
            ground_truth_points, init_points, GRID_SHAPE, bounds
        )
        INIT_POINT_Metrics = point_cloud_metrics
        INIT_POINT_Metrics.update(t)
    elif INIT_MODE == "random":
        init_points = None
    elif INIT_MODE == "mlp-attention" or INIT_MODE.startswith("mlp-attention-"):
        from src.Init_utils.mlp_attention_init_backup import calculate_initial_densities

        t0 = time.time()
        init_points = calculate_initial_densities(
            data_manager,
            resolution=mlp_params.get("h3_resolution", 7),
            bounds=bounds,
            points_to_generate=NUM_POINTS_TO_GENERATE,
            neighbor_layers=mlp_params.get("neighbor_layers", 6),
            keep_ratio=mlp_params.get("keep_ratio", 0.25),
            density_sample=mlp_params.get("density_sample", 0.75),
            strategy=mlp_params.get("strategy", "amplification"),
            cache_dir=f"./density_cache_{DATA_SOURCE}/",
            epochs=mlp_params.get("mlp_epochs", 100),
            epsilon=EPSILON,
            knn_k=KNN_K_PARAM,
        )
        INIT_POINT_TIME = time.time() - t0
        ground_truth_points = data_manager.inf_data[["longitude", "latitude"]].values
        point_cloud_metrics = calculate_point_cloud_metrics(
            ground_truth_points, init_points
        )
        t = convert_to_grid_and_eval(
            ground_truth_points, init_points, GRID_SHAPE, bounds
        )
        INIT_POINT_Metrics = point_cloud_metrics
        INIT_POINT_Metrics.update(t)
        if init_points is None:
            print("错误: MLP-Attention 初始化失败，无法继续。")
            return
    else:
        raise ValueError(f"未知的 INIT_MODE: {INIT_MODE}")

    print(
        f"初始化模式: {INIT_MODE}, 初始点数量: {None if init_points is None else len(init_points)}"
    )

    refiner = None
    print(f"{os.environ.get('CUDA_VISIBLE_DEVICES')=}")

    if MODEL_TYPE == "empty_loss":
        refiner = EmptySpaceRefiner(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
        )
    elif MODEL_TYPE == "only_attract":
        refiner = GenerativeRefiner(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
        )
    elif MODEL_TYPE == "TV-empty":
        refiner = TVRegularizedRefiner(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            lambda_tv=LAMBDA_REG,
            grid_size=GRID_SHAPE[0],
        )
    elif MODEL_TYPE == "TV-empty-kde-version":
        refiner = TVRegularizedRefiner(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            lambda_tv=LAMBDA_REG,
            grid_size=GRID_SHAPE[0],
            use_kde_tv=True,
        )
    elif MODEL_TYPE == "WDistance":
        refiner = WDistanceRefiner(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
        )
    elif MODEL_TYPE == "WDistanceCPUPlan":
        refiner = WDistanceRefinerCPUPlan(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
        )
    elif MODEL_TYPE == "WDistanceRefinerGPU" or MODEL_TYPE.startswith(
        "WDistanceRefinerGPU-"
    ):
        refiner = WDistanceRefinerGPU(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
            empty_penalty=config.get("model", {}).get("empty_penalty", 10.0),
        )
    elif MODEL_TYPE == "WDistanceRefinerGPUWithTV":
        refiner = WDistanceRefinerGPUWithTV(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
            empty_penalty=config.get("model", {}).get("empty_penalty", 10.0),
            lambda_tv=config.get("model", {}).get("lambda_tv", 0.1),
            grid_size=GRID_SHAPE[0],
        )
    elif (
        MODEL_TYPE == "WDistanceCPUPlanWithTV"
        or MODEL_TYPE == "WDistanceCPUPlanWithTV-hightv"
    ):
        from src.InverseMethods.GenerativeRefiner import WDistanceRefinerCPUPlanWithTV

        refiner = WDistanceRefinerCPUPlanWithTV(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
        )
    elif MODEL_TYPE == "ExactWDistance":
        refiner = ExactWDistanceRefiner(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            penalty_C=penalty_C,
        )
    elif MODEL_TYPE == "KNNRefiner":
        refiner = WDistanceRefinerKNN(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
            empty_penalty=config.get("model", {}).get("empty_penalty", 10.0),
        )
    elif MODEL_TYPE == "KNNExtenedRefiner":
        refiner = WDistanceRefinerKNNExtended(
            real_query_results=formatted_query_results,
            num_points_to_gen=NUM_POINTS_TO_GENERATE,
            bounds=bounds,
            device=DEVICE,
            init_points=init_points,
            residual_mode=RESIDUAL_MODE,
            sinkhorn_reg=0.05,
            penalty_C=penalty_C,
            empty_penalty=config.get("model", {}).get("empty_penalty", 10.0),
            influence_reg=config.get("model", {}).get("influence_reg", 0.1),
            influence_factor=config.get("model", {}).get("influence_factor", 1.0),
        )

    if refiner is None:
        exit("错误: 未能正确实例化 refiner，请检查 MODEL_TYPE 设置。")

    reconstructed_points = refiner.refine(
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        print_every=PRINT_EVERY,
        phase1_epochs=phase1_epochs,
        ground_truth_points_for_vis=data_manager.inf_data[
            ["longitude", "latitude"]
        ].values,
        bounds_for_vis=bounds,
        output_dir_for_vis=OUTPUT_DIR_VIS,
        batch_size=BATCH_SIZE,
    )

    os.makedirs(OUTPUT_DIR_VIS, exist_ok=True)
    plot_point_clouds(
        original_points=data_manager.inf_data[["longitude", "latitude"]].values,
        reconstructed_points=reconstructed_points,
        baseline_points=np.array(data_manager.knn_points),
        bounds=bounds,
        output_path=os.path.join(OUTPUT_DIR_VIS, "point_cloud_comparison.png"),
    )

    print("\n--- 开始最终评估 ---")
    ground_truth_points = data_manager.inf_data[["longitude", "latitude"]].values
    point_cloud_metrics = calculate_point_cloud_metrics(
        ground_truth_points, reconstructed_points
    )
    density_map_metrics = convert_to_grid_and_eval(
        ground_truth_points, reconstructed_points, GRID_SHAPE, bounds
    )

    from datetime import datetime
    import pytz

    china_timezone = pytz.timezone("Asia/Shanghai")
    timestamp = datetime.now(china_timezone).strftime("%Y%m%d_%H_%M")
    metrics_file_path = os.path.join(
        OUTPUT_DIR_VIS, f"evaluation_metrics_{timestamp}.txt"
    )

    save_config_outputs(OUTPUT_DIR_VIS, config, config_text, timestamp)

    with open(metrics_file_path, "w") as f:
        f.write(f"--- 评估结果 ({timestamp}) ---\n")
        # f.write(f"\n实验设置:\n")
        # f.write(f"  学习率: {LEARNING_RATE}\n")
        # f.write(f"  训练轮数: {EPOCHS}\n")
        # f.write(f"  全局轮数: {phase1_epochs}\n")
        # f.write(f"  精调轮数: {EPOCHS - phase1_epochs}\n")
        # f.write(f"  KNN K 参数: {KNN_K_PARAM}\n")
        # f.write(f"  查询比例: {QUERY_RATIO}\n")
        # f.write(f"  正则化参数: {LAMBDA_REG}\n")
        # f.write(f"  网格形状: {GRID_SHAPE}\n")
        # f.write(f"  数据点数: {NUM_POINTS_TO_GENERATE}\n")
        # f.write(f"  边界: {bounds}\n")
        # f.write(f"  实验方法: {type(refiner).__name__}\n")
        # f.write(f"  残差模式: {'启用' if RESIDUAL_MODE else '禁用'}\n")
        # f.write(f"  输出目录: {OUTPUT_DIR_VIS}\n")
        # f.write(f"  初始点生成方法: {INIT_MODE}\n")
        # f.write(f"  设备: {DEVICE}\n")
        if INIT_POINT_Metrics:
            f.write(f"\n初始点云的评估指标:\n")
            for key, value in INIT_POINT_Metrics.items():
                f.write(f"  {key}: {value:.6f}\n")
        f.write(f"\n最终生成点云的评估指标:\n")
        f.write("\n点云层级指标:\n")
        for key, value in point_cloud_metrics.items():
            f.write(f"  {key}: {value:.6f}\n")

        f.write("\n密度图层级指标:\n")
        for key, value in density_map_metrics.items():
            f.write(f"  {key}: {value:.6f}\n")

        f.write(f"\n点云初始化: {INIT_POINT_TIME:.6f}秒\n")
        f.write(
            f"  损失函数计算初始化: {getattr(refiner, 'loss_function_time', 0.0):.6f}秒\n"
        )
        f.write(
            f"  反向传播时间: {getattr(refiner, 'loss_backward_time', 0.0):.6f}秒\n"
        )

    # Save configs and human-readable texts alongside metrics
    try:
        save_config_outputs(OUTPUT_DIR_VIS, config, config_text, timestamp)
    except Exception as e:
        print(f"警告: 无法保存配置文件: {e}")

    print(f"评估指标已保存至: {metrics_file_path}")
    print(f"\n全部流程执行完毕。结果已保存在 '{OUTPUT_DIR_VIS}' 文件夹中。")

    # 把最后生成的npy文件移动到指定文件夹
    npy_src_path = os.path.join(OUTPUT_DIR_VIS, "pointdata", "final_points.npy")
    npy_dest_dir = f"./baselines-{DATA_SOURCE}/OURS/data/{QUERY_RATIO}_{QUERY_MODE}.npy"
    time_dest_road = f"./baselines-{DATA_SOURCE}/OURS/{QUERY_RATIO}_{QUERY_MODE}.txt"
    if EPSILON > 0:
        npy_dest_dir = npy_dest_dir.replace(
            ".npy", f"_eps{EPSILON}_qm{QUERY_MODE}_qr{QUERY_RATIO}.npy"
        )
        time_dest_road = time_dest_road.replace(
            ".txt", f"_eps{EPSILON}_qm{QUERY_MODE}_qr{QUERY_RATIO}.txt"
        )
    if not os.path.exists(npy_dest_dir):
        os.makedirs(os.path.dirname(npy_dest_dir), exist_ok=True)
    if not os.path.exists(time_dest_road):
        os.makedirs(os.path.dirname(time_dest_road), exist_ok=True)
    with open(time_dest_road, "w") as f:
        f.write(
            f"{INIT_POINT_TIME + getattr(refiner, 'loss_function_time', 0.0) + getattr(refiner, 'loss_backward_time', 0.0):.6f}\n"
        )
    os.makedirs(os.path.dirname(npy_dest_dir), exist_ok=True)
    import shutil

    shutil.copyfile(npy_src_path, npy_dest_dir)
    print(f"已将最终生成的点云数据复制到: {npy_dest_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run generative reconstruction with configurable params."
    )
    parser.add_argument(
        "--config", type=str, help="Path to a JSON file to override `config`"
    )
    parser.add_argument(
        "--config_text", type=str, help="Path to a JSON file to override `config_text`"
    )
    args = parser.parse_args()
    main(cmd_config_path=args.config, cmd_config_text_path=args.config_text)
