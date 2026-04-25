import os, json
import torch
from src.GMM import GaussianMixtureModel
from src.Toolbox import DataManagement
from matplotlib import pyplot as plt

class KNNAttackPipeline(object):
    def __init__(self, settings_path, eval=False):
        # 根目录是该文件的上级目录的上级目录
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 读取配置文件
        settings = None
        with open(settings_path, 'r') as f:
            settings = json.load(f)
        # 文件路径
        aux_file_path = os.path.join(root, settings['aux_file_path'])  #某个agent拥有的数据
        inf_file_path = os.path.join(root, settings['inf_file_path'])  #要去推断的目标的数据
        # 数据管理
        self.data_management = DataManagement(aux_file_path, inf_file_path)
        # 模型
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_save_path = os.path.join(root, settings['model_save_path'])
        self.pic_save_path = os.path.join(root, settings['pic_save_path'])
        self.num_components = settings['num_components']
        # self.model = GaussianMixtureModel(num_components=self.num_components).to(self.device)
        self.model   = GaussianMixtureModel(num_components=self.num_components).to(self.device)
        self.num_epochs = settings['num_epochs']

    
    def train_orgin(self):
        train_data = self.data_management.inf_orgin_grid
        target_sum = self.data_management.inf_data_len
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        num_epochs = self.num_epochs
        last_loss = 0
        # train_data是一个n*m的矩阵，每个元素代表一个网格的数据量

        long_len = self.data_management.inf_data['longitude'].max() - self.data_management.inf_data['longitude'].min()
        lat_len = self.data_management.inf_data['latitude'].max() - self.data_management.inf_data['latitude'].min()
        long_len = long_len / self.data_management.grid_n
        lat_len = lat_len / self.data_management.grid_m

        long_min = self.data_management.inf_data['longitude'].min()
        lat_min = self.data_management.inf_data['latitude'].min()

        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0
            for i in range(len(train_data)):
                for j in range(len(train_data[i])):
                    x1 = i * long_len + long_min
                    x2 = (i + 1) *long_len + long_min
                    y1 = j * lat_len + lat_min
                    y2 = (j + 1) * lat_len + lat_min
                    target = torch.tensor(train_data[i][j], device=self.device)
                    pred = self.model.integrateRectangle(x1, x2, y1, y2)
                    loss = (pred - target).pow(2)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
            
            # 打印统计信息
            avg_loss = total_loss / len(train_data)
            last_loss = avg_loss
            print(f"Epoch [{epoch+1}/{num_epochs}], avg_loss: {avg_loss:.4f}, total_loss: {total_loss:.4f}")
        save_path = os.path.join(self.model_save_path, f'origin_{self.num_components}_{epoch}_{last_loss:.4f}.pth')
        torch.save(self.model.state_dict(), save_path)

    def train(self):
        train_data = self.data_management.knn_result
        target_sum = sum([train_data[i][3] for i in range(len(train_data))])

        # 归一化 TODO:这里修改了值
        # for i in range(len(train_data)):
        #     train_data[i][3] /= target_sum

        # 优化器
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        # 训练循环
        # 训练循环
        num_epochs = self.num_epochs
        batch_size = 128
        last_loss = 0
        num_epochs = self.num_epochs
        last_loss = 0
        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0
            for sample in train_data:
                # 获取数据并转换为张量
                x0 = sample[0]
                y0 = sample[1]
                r = sample[2]
                target = torch.tensor(sample[3], device=self.device)
                # 前向传播
                pred = self.model.integrateCircle(x0, y0, r) * target_sum
                # 计算损失
                loss = (pred - target).pow(2)
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            # 打印统计信息
            avg_loss = total_loss / len(train_data)
            last_loss = avg_loss
            print(f"Epoch [{epoch+1}/{num_epochs}], avg_loss: {avg_loss:.4f}, total_loss: {total_loss:.4f}")
        save_path = os.path.join(self.model_save_path, f'{self.num_components}_{epoch}_{last_loss:.4f}.pth')
        torch.save(self.model.state_dict(), save_path)

    def plot_model_density(self, x_range=(115.75, 117.25), y_range=(39.25, 41.25)):
        self.model.eval()
        with torch.no_grad():
            x = torch.linspace(*x_range, 200).to(self.device)
            y = torch.linspace(*y_range, 200).to(self.device)
            density = self.model(x, y).cpu().numpy()
        print(density.shape)    
        plt.figure(figsize=(10, 8))
        plt.imshow(density.T, origin='lower', extent=[*x_range, *y_range])
        plt.colorbar(label='Density')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('GMM Density Distribution')
        plt.savefig(os.path.join(self.pic_save_path, f'{self.num_components}_model_density.png'), dpi=450)
        # plt.show()
        plt.close()

    def plot_inf_density(self):
        road = os.path.join(self.pic_save_path, 'inf_density.png')
        self.data_management.plot_inf_grid_data(road)

    def load_model(self):
        model_path = os.path.join(self.model_save_path, '250_9_0.pth')
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()

if __name__ == '__main__':
    pass
# 插值的方法
# Nerf的方法