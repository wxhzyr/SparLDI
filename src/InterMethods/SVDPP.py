import numpy as np
import time
from collections import defaultdict
from sklearn.model_selection import train_test_split

class SVDPP(object):
    def __init__(self, epoch, eta, userNums, itemNums, ku=0.001, km=0.001, f=30, save_model=False):
        super(SVDPP, self).__init__()
        self.epoch = epoch
        self.userNums = userNums
        self.itemNums = itemNums
        self.eta = eta
        self.ku = ku
        self.km = km
        self.f = f
        self.save_model = save_model

        self.U = None
        self.M = None
        self.Udict = {}
        self.meanV = 0
        self.bu = None
        self.bi = None
        self.y = None  # 初始化为 None，将在 fit 中赋值

    def fit(self, train):
        # 构建用户行为字典
        self.Udict = defaultdict(list)
        for sample in train:
            uid = sample[0]
            iid = sample[1]
            self.Udict[uid].append(iid)

        # 计算全局平均评分
        all_ratings = [v for u, i, v in train]
        if not all_ratings:
            self.meanV = 1.0
        else:
            self.meanV = np.mean(all_ratings)
            self.meanV = max(0.0, min(1000.0, self.meanV))  # 限制在 1-5 之间

        # 初始化参数
        try:
            assert self.itemNums >= 0 and self.f >= 0, "itemNums or f must be non-negative"
            self.y = np.zeros((self.itemNums + 1, self.f), dtype=np.float32) + 0.1
            assert self.y is not None, "self.y initialization failed"
        except Exception as e:
            print(f"Error initializing parameters: {e}")
            raise RuntimeError("Model initialization failed") from e

        # 初始化 U, M, bu, bi
        init_v = np.sqrt(max((self.meanV - 1) / self.f, 0)) if self.f != 0 else 0
        self.U = init_v + np.random.uniform(-0.01, 0.01, (self.userNums + 1, self.f))
        self.M = init_v + np.random.uniform(-0.01, 0.01, (self.itemNums + 1, self.f))
        self.bu = np.zeros(self.userNums + 1)
        self.bi = np.zeros(self.itemNums + 1)

        start = time.time()
        for epoch in range(self.epoch):
            sumRmse = 0.0
            for sample in train:
                uid, iid, vij = sample
                sumYj, sqrt_Ni = self.get_Yi(uid)

                # 预测和损失计算
                p = self.meanV + self.bu[uid] + self.bi[iid] + np.sum(self.M[iid] * (self.U[uid] + sumYj))
                error = vij - p
                sumRmse += error ** 2

                # 梯度更新
                deltaU = error * self.M[iid] - self.ku * self.U[uid]
                deltaM = error * (self.U[uid] + sumYj) - self.km * self.M[iid]
                self.U[uid] += self.eta * deltaU
                self.M[iid] += self.eta * deltaM
                self.bu[uid] += self.eta * (error - self.ku * self.bu[uid])
                self.bi[iid] += self.eta * (error - self.km * self.bi[iid])

                # 更新隐式特征 y
                if interactions := self.Udict.get(uid, []):
                    valid_iids = [iid for iid in interactions if 1 <= iid <= self.itemNums]
                    for iid in valid_iids:
                        self.y[iid] += self.eta * (error * self.M[iid] / sqrt_Ni - self.ku * self.y[iid])

            trainRmse = np.sqrt(sumRmse / len(train)) if sumRmse > 0 else np.nan
            print(f"Epoch {epoch} - Train RMSE: {trainRmse:.4f}")

            # 验证集评估
            if len(train) > 0 and epoch % 10 == 0:
                train_data, val_data = train_test_split(train, test_size=0.2, random_state=42)
                _, valRmse = self.evaluate(val_data)
                print(f"Epoch {epoch} - Val RMSE: {valRmse:.4f}")

        print(f"Training completed in {time.time() - start:.2f}s")

    def evaluate(self, val):
        loss = 0.0
        predictions = []
        for sample in val:
            uid, iid, vij = sample

            if uid < 1 or uid > self.userNums or iid < 1 or iid > self.itemNums:
                continue

            sumYj, _ = self.get_Yi(uid)
            pred = self.meanV + self.bu[uid] + self.bi[iid] + np.sum(self.M[iid] * (self.U[uid] + sumYj))
            pred = max(0.0, min(1000.0, pred))  # 评分约束
            predictions.append(pred)
            loss += (pred - vij) ** 2

        rmse = np.sqrt(loss / len(predictions)) if predictions else 0.0
        return predictions, rmse

    def predict(self, test):
        return self.evaluate(test)[0]

    def get_Yi(self, uid):
        interactions = self.Udict.get(uid, [])
        num_inter = len(interactions)
        if num_inter == 0:
            return np.zeros(self.f), 1e-6

        valid_iids = [iid for iid in interactions if 1 <= iid <= self.itemNums]
        if not valid_iids:
            return np.zeros(self.f), np.sqrt(num_inter) if num_inter > 0 else 1e-6

        sqrt_ni = np.sqrt(num_inter)
        y_avg = np.mean(self.y[valid_iids], axis=0)
        return y_avg / sqrt_ni, sqrt_ni
