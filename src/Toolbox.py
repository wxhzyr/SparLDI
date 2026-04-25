import pandas as pd
from sklearn.neighbors import NearestNeighbors
import numpy as np
import matplotlib.pyplot as plt
import os

import numpy as np
from scipy.stats import entropy
from scipy.stats import wasserstein_distance

def kl_divergence(A, B):
    """
    计算两个二维矩阵每一行之间的 KL 散度
    :param A: 第一个二维 numpy 数组
    :param B: 第二个二维 numpy 数组
    :return: KL 散度的 numpy 数组
    """
    A = (A - np.min(A)) / (np.max(A) - np.min(A))
    B = (B - np.min(B)) / (np.max(B) - np.min(B))
    nonzero_values_matrix1 = A[A > 0]
    nonzero_values_matrix2 = B[B > 0]
    # print(nonzero_values_matrix1)
    hist1, bin_edges = np.histogram(nonzero_values_matrix1, bins=len(nonzero_values_matrix1), density=True)
    hist2, _ = np.histogram(nonzero_values_matrix2, bins=bin_edges, density=True)
    # 添加平滑项，避免零值
    hist1 = hist1 / np.sum(hist1)
    hist2 = hist2 / np.sum(hist2)

    hist1 += 1e-10
    hist2 += 1e-10
    kl_divergence = entropy(hist1, hist2)
    return kl_divergence


def js_divergence(A, B):
    """
    计算两个二维矩阵每一行之间的 JS 散度
    :param A: 第一个二维 numpy 数组
    :param B: 第二个二维 numpy 数组
    :return: JS 散度的 numpy 数组
    """
    m = 0.5 * (A + B)
    return 0.5 * kl_divergence(A, m) + 0.5 * kl_divergence(B, m)
    # return 0.5 * entropy(A, m) + 0.5 * entropy(B, m)

def wasserstein_dis(A, B):
    nonzero_values_matrix1 = A[A > 0]
    nonzero_values_matrix2 = B[B > 0]
    wasserstein_dist = wasserstein_distance(nonzero_values_matrix1, nonzero_values_matrix2)
    return wasserstein_dist

# 示例使用
# A = np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]])
# B = np.array([[0.2, 0.3, 0.5], [0.4, 0.2, 0.4]])

# kl = kl_divergence(A, B)
# js = js_divergence(A, B)

# print("KL 散度:", kl)
# print("JS 散度:", js)


class DataManagement():
    def __init__(self, aux_file_path, inf_file_path, knn_query_ratio=0.01, knn_k=5, grid_size=0.05, query_mode="random", epsilon=-1):
        if 'vehicle' in aux_file_path:
            self.city = 'ChengDu'
        else:
            self.city = 'BeiJing'


        self.aux_file_path = aux_file_path
        self.inf_file_path = inf_file_path
        self.aux_data = self.read_geo_data(aux_file_path)
        self.inf_data = self.read_geo_data(inf_file_path)
        # inf_data里数据总量
        self.inf_data_len = len(self.inf_data)
        self.epsilon = epsilon


        print("数据读入成功")
        self.norm_len = 1
        self.data_normalization()
        self.grid_size = grid_size
        self.grid_n    = int(2 / self.grid_size)
        self.grid_m    = int(2 / self.grid_size)
        self.inf_grid  = np.zeros((self.grid_n, self.grid_m))
        # self.plot_point()
        self.knn_query_ratio = knn_query_ratio
        self.knn_k  = knn_k
        self.query_mode = query_mode
        self.knn_result, self.knn_points = self.cal_knn()
        self.knn_points = list(set(self.knn_points))
        self.knn_points_grid = np.zeros((self.grid_n, self.grid_m))

        

        
        print("KNN结果生成成功")

        # t = self.count_union_cicle() # t = (1529, 7)
        # print(t)

        # 利用inf原始数据从网格化角度看gmm能否还原inf数据
        long_len = self.inf_data['longitude'].max() - self.inf_data['longitude'].min()
        lat_len = self.inf_data['latitude'].max() - self.inf_data['latitude'].min()
        long_len = long_len / self.grid_n
        lat_len = lat_len / self.grid_m
        self.inf_orgin_grid = np.zeros((self.grid_n, self.grid_m))
        for i in range(self.inf_data_len):
            x = self.inf_data.loc[i]['longitude'] - self.inf_data['longitude'].min()
            x = int(x / long_len)
            y = self.inf_data.loc[i]['latitude'] - self.inf_data['latitude'].min()
            y = int(y / lat_len)
            if x == self.grid_n:
                x -= 1
            if y == self.grid_m:
                y -= 1
            self.inf_orgin_grid[x][y] += 1.0

        print(f"{self.inf_data['longitude'].min()}, {self.inf_data['latitude'].min()}, {long_len}, {lat_len}")
        # self.knn_points相当于是knn采样后的矩阵，而inf_orgin_grid是原始数据的矩阵，我们希望利用采样后的矩阵得到原始矩阵的分布，也就是补全后绘制的两个矩阵尽可能相似
        # for i in range(len(self.knn_points)):
        #     x = self.knn_points[i][0] - self.inf_data['longitude'].min()
        #     x = int(x / long_len)
        #     y = self.knn_points[i][1] - self.inf_data['latitude'].min()
        #     y = int(y / lat_len)
        #     if x == self.grid_n:
        #         x -= 1
        #     if y == self.grid_m:
        #         y -= 1
        #     self.knn_points_grid[x][y] += 1.0

        # self.knn_points_grid_empty_entry = self.cal_empty_entry()
        # self.knn_points_mask = np.zeros((self.grid_n, self.grid_m))
        # for i in range(self.grid_n):
        #     for j in range(self.grid_m):
        #         if self.knn_points_grid[i][j] > 0:
        #             self.knn_points_mask[i][j] = 1
        #         elif self.knn_points_grid_empty_entry[i][j] > 0:
        #             self.knn_points_mask[i][j] = 1

        # self.plot_matrices(self.inf_orgin_grid, self.knn_points_grid)

        # 释放原始数据
        # self.aux_data = None
        # self.inf_data = None
        
        # import gc
        # gc.collect()
                

    def plot_matrices(self, original_matrix, completed_matrix):
        """
        绘制原始矩阵与补全矩阵的对比热图
        参数:
            original_matrix : numpy.ndarray  原始低秩矩阵
            completed_matrix : numpy.ndarray  MLP补全后的矩阵
        """
        # 创建并排子图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 绘制原始矩阵热图
        im1 = ax1.imshow(original_matrix, cmap='viridis', aspect='auto')
        ax1.set_title("Original Matrix")
        fig.colorbar(im1, ax=ax1)

        # 绘制补全矩阵热图
        im2 = ax2.imshow(completed_matrix, cmap='viridis', aspect='auto')
        ax2.set_title("Sampling Matrix")
        fig.colorbar(im2, ax=ax2)

        # 调整布局并显示
        plt.tight_layout()
        if not os.path.exists(f'./Pics/sample/{self.knn_query_ratio}-{self.knn_k}-com.png'):
            # os.remove(f'./Pics/sample/{self.knn_query_ratio}-{self.knn_k}-com.png')
            plt.savefig(f'./Pics/sample/{self.knn_query_ratio}-{self.knn_k}-com.png', dpi=450)


    def read_geo_data(self, road):
        # 参数意义解释
        # timestamp    - 时间戳
        # com(company) - 公司
        # id1          - 手机号
        # id2          - 车牌号
        # longitude    - 经度
        # latitude     - 纬度
        # gid          - 群组编号，编号从1-20，共20个群组
        column_names = ['timestamp','com', 'id1', 'id2', 'longitude', 'latitude', 'gid']
        # dtype_list = {'id1':str, 'id2':str,'com':str,'timestamp':str, 'longitude':float, 'latitude':float, 'gid':int}
        data_csv = pd.read_csv(filepath_or_buffer=road, names=column_names, sep=',')
        data_csv = data_csv.astype({
        'id1': str,
        'id2': str,
        'com': str,
        'timestamp': str,
        'longitude': float,
        'latitude': float,
        'gid': int
    })
        data_csv =data_csv[(data_csv['gid']==2)]
        data_csv = data_csv.reset_index(drop=True)
        return data_csv

    def data_normalization(self):
        # 将经纬度归一化到[-l, l]区间
        # self.aux_data['longitude'] = (self.aux_data['longitude'] - self.aux_data['longitude'].mean()) / self.aux_data['longitude'].std()
        # self.aux_data['latitude'] = (self.aux_data['latitude'] - self.aux_data['latitude'].mean()) / self.aux_data['latitude'].std()
        # len = max - min，把longitude分为self.grid_n份, latitude分为self.grid_m份，然后将其在表内的下标归一化到[-1, 1]区间
        # long_len = self.aux_data['longitude'].max() - self.aux_data['longitude'].min()
        # lat_len = self.aux_data['latitude'].max() - self.aux_data['latitude'].min()
        # for i in range(len(self.inf_data)):
        #     self.inf_data.loc[i]['longitude'] = (self.inf_data.loc[i]['longitude'] - self.inf_data['longitude'].min()) / long_len * 2 - 1
        #     self.inf_data.loc[i]['latitude'] = (self.inf_data.loc[i]['latitude'] - self.inf_data['latitude'].min()) / lat_len * 2 - 1
        pass


    def plot_point(self):
        # 将inf_data的点画在图上
        plt.scatter(self.inf_data['longitude'], self.inf_data['latitude'], s=1)
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.title('Inf Data Distribution')
        plt.savefig('inf_data.png', dpi=450)
        plt.close()

    def get_inf_grid_data(self):
        pass
        # 针对data生成网格数据，一个网格包含所有在其内部和上边界的点
        # grid_data是一个二维数组，其值为那个网格内的点的数量
        # 遍历inf_data，将每个点放入对应的网格
        # for i in range(self.inf_data_len):
        #     x = self.inf_data.loc[i]['longitude']
        #     y = self.inf_data.loc[i]['latitude']
        #     x = int((x + 1) / self.grid_size) - 1
        #     y = int((y + 1) / self.grid_size) - 1
        #     self.inf_grid[x][y] += 1 / self.inf_data_len
            # print(x, y, self.inf_grid[x][y])
    def add_planar_laplace_noise(self, original_lon, original_lat, epsilon, random_seed):
        """
        对一组坐标应用平面拉普拉斯噪声以实现geo-indistinguishability。
        [cite_start][cite: 13, 60, 311]

        Args:
            original_lon (np.array): 原始经度数组。
            original_lat (np.array): 原始纬度数组。
            epsilon (float): 隐私参数。值越小，隐私保护越强，噪声越大。
            random_seed (int): 用于复现结果的随机种子。

        Returns:
            tuple (np.array, np.array): 包含 (noisy_longitude, noisy_latitude) 的元组。
        """
        from scipy.special import lambertw # 用于计算朗伯W函数
        # 为此函数初始化一个独立的随机数生成器，以保证可复现性
        rng = np.random.default_rng(random_seed)
        
        num_points = len(original_lon)
        if num_points == 0:
            return np.array([]), np.array([])

        # [cite_start]1. 从 [0, 2*pi) 上的均匀分布中抽取角度 theta [cite: 329]
        theta = rng.uniform(0, 2 * np.pi, num_points)
        
        # [cite_start]2. 从 [0, 1) 上的均匀分布中抽取 p，用于逆变换采样 [cite: 332]
        p = rng.uniform(0, 1, num_points)
        
        # [cite_start]3. 计算半径 r，使用累积分布函数(CDF)的反函数 [cite: 332, 333]
        # [cite_start]论文 [cite: 333] 给出 r = C_eps_inv(p) = -1/epsilon * (W_{-1}((p-1)/e) + 1)
        # [cite_start]W_{-1} 是朗伯W函数的 -1 分支 [cite: 334]
        lambert_arg = (p - 1) / np.e
        
        # [cite_start]使用 k=-1 选择 -1 分支 [cite: 334]。
        # lambertw 可能返回复数，我们只取其实部。
        r = -1/epsilon * (np.real(lambertw(lambert_arg, k=-1)) + 1)
        
        # [cite_start]4. 将极坐标噪声 (r, theta) 转换为笛卡尔坐标偏移量 [cite: 318, 394]
        delta_lon = r * np.cos(theta)
        delta_lat = r * np.sin(theta)
        
        # 5. 将噪声添加到原始位置
        noisy_lon = original_lon + delta_lon
        noisy_lat = original_lat + delta_lat
        
        return noisy_lon, noisy_lat


    def gen_queries_greedy(self, data_csv, sample_ratio, random_seed):
        query = data_csv.sample(frac=sample_ratio, random_state=random_seed, replace=True)
        # print(query.head(2))
        query = query.reset_index(drop=True)
        query = query[['longitude', 'latitude']]
        # print(query.head(2))
        # now we add noise on the query points
        noise = np.random.normal(0, 0.0001, query.shape)
        query['used_longitude'] = query['longitude'] + noise[:,0]
        query['used_latitude'] = query['latitude'] + noise[:,1]
        # print
        # print(query_array.head(2))

        query_array = query[['used_longitude', 'used_latitude']]
        # print(query_array.head(2))
        # if print_flag:
        #     print(query.head(2))
        return query_array.to_numpy()

    def gen_queries(self, data_csv, sample_ratio, random_seed):
        np.random.seed(random_seed) # 设置随机种子以保证结果可复现

        num_points_to_generate = int(len(data_csv) * sample_ratio)
        if num_points_to_generate == 0:
            return np.array([]).reshape(0,2) # 如果生成点数为0，返回空数组

        lon_min, lon_max = data_csv['longitude'].min(), data_csv['longitude'].max()
        lat_min, lat_max = data_csv['latitude'].min(), data_csv['latitude'].max()

        # 生成在边界内的随机经纬度
        random_longitudes = np.random.uniform(lon_min, lon_max, num_points_to_generate)
        random_latitudes = np.random.uniform(lat_min, lat_max, num_points_to_generate)

        # 创建包含生成点的DataFrame
        query_df = pd.DataFrame({
            'longitude': random_longitudes,
            'latitude': random_latitudes
        })

        # 添加噪声
        noise = np.random.normal(0, 0.0001, (num_points_to_generate, 2))
        query_df['used_longitude'] = query_df['longitude'] + noise[:,0]
        query_df['used_latitude'] = query_df['latitude'] + noise[:,1]

        # if self.epsilon > 0:
        #     used_longitudes, used_latitudes = self.add_planar_laplace_noise(
        #         original_lon=random_longitudes,
        #         original_lat=random_latitudes,
        #         epsilon=self.epsilon,
        #         random_seed=random_seed
        #     )
        #     query_df['used_longitude'] = used_longitudes
        #     query_df['used_latitude'] = used_latitudes
        query_array = query_df[['used_longitude', 'used_latitude']]
        return query_array.to_numpy()

    def gen_queries_poi(self, poi_road='./taxi_data/poi_midpoints_query.npy', sample_ratio=0.01, random_seed=42):
        if self.city == 'ChengDu':
            poi_road = './taxi_data/Chengdu_poi_midpoints_query.npy'
        np.random.seed(random_seed) # 设置随机种子以保证结果可复现
        # npy是N*2的数组，先经度后维度
        poi_data = np.load(poi_road)
        num_points_to_generate = int(len(self.inf_data) * sample_ratio)
        if num_points_to_generate == 0:
            return np.array([]).reshape(0,2) # 如果生成点数为0，返回空数组
        if num_points_to_generate > len(poi_data):
            num_points_to_generate = len(poi_data)
        selected_indices = np.random.choice(len(poi_data), num_points_to_generate, replace=False)
        selected_poi = poi_data[selected_indices]
        return selected_poi


    def cal_knn(self):
        random_seed = 42
        knn_query = None
        if self.query_mode == "random":
            knn_query = self.gen_queries(self.inf_data, self.knn_query_ratio, random_seed)
        elif self.query_mode == "greedy":
            knn_query = self.gen_queries_greedy(self.inf_data, self.knn_query_ratio, random_seed)
        elif self.query_mode == "poi":
            knn_query = self.gen_queries_poi(sample_ratio=self.knn_query_ratio, random_seed=random_seed)
        else:
            print(self.query_mode)

        all_data = pd.concat([self.inf_data, self.aux_data])

        if self.knn_k == 1:
            # 如果k=1，进入特殊情况，就返回一个点
            print("特殊情况，必定返回一个点")
            all_data = self.inf_data

        nn = NearestNeighbors(n_neighbors=self.knn_k).fit(all_data[['longitude', 'latitude']])

        distances, indices = nn.kneighbors(knn_query)

        knn_tuples = []
        points_of_knn = []

        target_com = self.inf_data.iloc[0]['com']
        rng_seed = np.random.default_rng(random_seed)
        jitter_sum = 0

        # 统计一下扰动的绝对值的均值和方差，分开统计经度和纬度的
        jitter_values = {
            'longitude': [],
            'latitude': []
        }

        for i, (distance, index) in enumerate(zip(distances, indices)):
            knn_res = all_data.iloc[index]
            # 再添加一个维度，不光是包含点数，还加上哪些点的坐标，用tmp记录一下满足条件的点的坐标，tmp的每个元组是一个点的经纬度
            tmp = []
            for idx, row in knn_res.iterrows():
                if row.loc['com'] == target_com and self.epsilon > 0:
                    # 给返回结果添加扰动
                    long = row.loc['longitude']
                    lat  = row.loc['latitude']
                    # 添加扰动
                    long , lat = self.add_planar_laplace_noise(
                        original_lon=np.array([long]),
                        original_lat=np.array([lat]),
                        epsilon=self.epsilon,
                        random_seed=rng_seed.integers(0, 2**31 - 1)
                    )
                    # 返回的是numpy数组，转成float
                    long = float(long[0])
                    lat  = float(lat[0])
                    jitter_values['longitude'].append(long - row.loc['longitude'])
                    jitter_values['latitude'].append(lat - row.loc['latitude'])
                    tmp.append((long, lat))
                    jitter_sum += 1
                    points_of_knn.append((long, lat))
                elif row.loc['com'] == target_com:
                    long = row.loc['longitude']
                    lat  = row.loc['latitude']
                    tmp.append((long, lat))
                    points_of_knn.append((long, lat))
            knn_tuples.append([knn_query[i][0], knn_query[i][1], distance.max(), len(knn_res[knn_res['com']==target_com]), tmp])

        # for i, (distance, index) in enumerate(zip(distances, indices)):
        #     knn_res = all_data.iloc[index]
        #     for idx, row in knn_res.iterrows():
        #         if row.loc['com'] == target_com:
        #             points_of_knn.append((row.loc['longitude'], row.loc['latitude']))

        print(f"添加扰动的点个数为: {jitter_sum}")
        # 计算扰动的均值和方差
        if jitter_sum > 0:
            lon_jitter_array = np.array(jitter_values['longitude'])
            lat_jitter_array = np.array(jitter_values['latitude'])
            print(f"经度扰动均值: {np.mean(lon_jitter_array)}, 方差: {np.var(lon_jitter_array)}")
            print(f"纬度扰动均值: {np.mean(lat_jitter_array)}, 方差: {np.var(lat_jitter_array)}")
            # 计算一下这个扰动值大概对应现实直线距离多少
            avg_distance = np.mean(np.sqrt(lon_jitter_array**2 + lat_jitter_array**2))
            print(f"平均扰动对应的直线距离约为: {avg_distance * 111000} 米") # 大约每度111公里
        return knn_tuples, points_of_knn

    def cal_empty_entry(self):

        coverage_grid = np.zeros((self.grid_n, self.grid_m))  # 记录被圆覆盖的网格
        long_min = self.inf_data['longitude'].min()
        lat_min = self.inf_data['latitude'].min()
        
        for (cx, cy, radius, _) in self.knn_result:
            # 计算圆的覆盖范围（网格坐标系）
            x_radius = radius / (self.inf_data['longitude'].max() - long_min) * self.grid_n
            y_radius = radius / (self.inf_data['latitude'].max() - lat_min) * self.grid_m
            
            # 计算覆盖的网格范围
            x_center = (cx - long_min) / (self.inf_data['longitude'].max() - long_min) * self.grid_n
            y_center = (cy - lat_min) / (self.inf_data['latitude'].max() - lat_min) * self.grid_m
            
            # 遍历可能覆盖的网格
            for x in range(int(x_center - x_radius), int(x_center + x_radius) + 1):
                for y in range(int(y_center - y_radius), int(y_center + y_radius) + 1):
                    if 0 <= x < self.grid_n and 0 <= y < self.grid_m:
                        # 计算网格中心到圆心的距离
                        grid_center_x = (x + 0.5) * self.grid_size
                        grid_center_y = (y + 0.5) * self.grid_size
                        distance = ((grid_center_x - x_center)**2 + (grid_center_y - y_center)**2)**0.5
                        
                        if distance <= x_radius:  # 网格中心在圆内
                            coverage_grid[x][y] += 1

        # 标记被覆盖但无点的网格
        empty_coverage = np.where((coverage_grid > 0) & (self.knn_points_grid == 0), 1, 0)
        
        return empty_coverage

    def plot_inf_grid_data(self, road, x_range=(115.75, 117.25), y_range=(39.25, 41.25)):
        # 这里的self.inf_grid是一个二维数组，其值为那个网格内的点的数量
        # print(self.inf_grid.shape)
        # print(self.inf_grid[0])
        # print(self.inf_grid[1])
        plt.imshow(self.inf_orgin_grid, origin='lower', extent=[*x_range, *y_range])
        plt.colorbar(label='Density')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Inf Data Distribution')
        plt.savefig(road, dpi=450)


    def count_union_cicle(self):
        # 统计 self.knn_result 中相交的圆有哪些，统计重叠的个数和次数
        # 一个圆的定义为(x, y, r)，其中(x, y)为圆心坐标，r为半径
        # 两个圆相交的条件是两个圆心之间的距离小于两个圆的半径之和
        # 遍历所有的圆，然后计算和其他圆的距离，如果小于半径之和，则相交
        # 这里的self.knn_result是一个二维数组，其值为(x, y, distance, count)
        times = 0
        knn_len = len(self.knn_result)
        maxn = 0
        mp = {0:0, 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0, 8:0, 9:0}
        for i in range(knn_len):
            tmp =  0
            for j in range(i+1, knn_len):
                x1, y1, r1 = self.knn_result[i][:3]
                x2, y2, r2 = self.knn_result[j][:3]
                if (x1 - x2) ** 2 + (y1 - y2) ** 2 < (r1 + r2) ** 2:
                    times += 1
                    tmp   +=1
            maxn = max(maxn, tmp)
            mp[tmp] += 1
        return times, maxn, mp
