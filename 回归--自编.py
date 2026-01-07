# -*- coding:utf-8 -*-
'''
    @Project   :机器学习--期末作业 
    @FileName  :回归--自编.py
    @Time      :2025/12/31-8:36
    @Author    :张越
'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Microsoft YaHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class MyLinearRegression:
    def __init__(self, learning_rate=0.01, max_iter=2000, tol=1e-4):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None
        self.bias = None
        self.losses = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples, n_features = X.shape

        # 初始化参数
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        prev_loss = float('inf')

        for i in range(self.max_iter):
            # 预测
            y_pred = X.dot(self.weights) + self.bias
            # 损失（MSE）
            loss = np.mean((y - y_pred) ** 2)
            self.losses.append(loss)

            # 梯度
            dw = (-2 / n_samples) * X.T.dot(y - y_pred)
            db = (-2 / n_samples) * np.sum(y - y_pred)

            # 更新
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # 收敛判断
            if abs(prev_loss - loss) < self.tol:
                print(f"模型在第 {i+1} 轮迭代后收敛。")
                break
            prev_loss = loss

    def predict(self, X):
        X = np.array(X)
        return X.dot(self.weights) + self.bias


# 1. 加载数据
file_path = r"F:\机器学习--期末作业\SeoulBikeData.csv"
df = pd.read_csv(file_path, encoding='latin1')

# 2. 数据预处理
df = df[df['Functioning Day'] == 'Yes'].copy()
df.drop(columns=['Functioning Day'], inplace=True)

df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')

# 提取时间特征
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Weekday'] = df['Date'].dt.weekday
df['IsWeekend'] = (df['Weekday'] >= 5).astype(int)
df['IsDaytime'] = ((df['Hour'] >= 6) & (df['Hour'] <= 18)).astype(int)

# 分类变量编码
season_map = {'Winter': 0, 'Spring': 1, 'Summer': 2, 'Autumn': 3}
holiday_map = {'No Holiday': 0, 'Holiday': 1}
df['Seasons'] = df['Seasons'].map(season_map)
df['Holiday'] = df['Holiday'].map(holiday_map)

df.drop('Date', axis=1, inplace=True)

# 分离特征与标签
X = df.drop('Rented Bike Count', axis=1)
y = df['Rented Bike Count']

# 标准化（对梯度下降至关重要）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# 3. 训练自编模型
my_lr = MyLinearRegression(learning_rate=0.01, max_iter=2000)
my_lr.fit(X_train, y_train)

# 4. 预测与评估
y_pred = my_lr.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE  : {mse:.2f}")
print(f"MAE  : {mae:.2f}")
print(f"R²   : {r2:.4f}")

# 5. 可视化

# (1) 损失函数变化曲线
plt.figure(figsize=(8, 4))
plt.plot(my_lr.losses, color='purple')
plt.title('自编线性回归 - 训练损失（MSE）变化')
plt.xlabel('迭代次数')
plt.ylabel('Loss (MSE)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('损失函数变化曲线', dpi=300, bbox_inches='tight')
plt.show()

# (2) 实际值 vs 预测值散点图
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='teal', edgecolor='k', linewidth=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='理想预测线')
plt.xlabel('实际租赁数量')
plt.ylabel('预测租赁数量')
plt.title(f'自编线性回归：实际 vs 预测\n(R2 = {r2:.4f})')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('真实值与预测值--自编', dpi=300, bbox_inches='tight')
plt.show()

# (3) 残差图（展示误差分布）
residuals = y_test - y_pred
plt.figure(figsize=(8, 4))
plt.scatter(y_pred, residuals, alpha=0.6, color='orange')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('预测值')
plt.ylabel('残差 (实际 - 预测)')
plt.title('残差分析图')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('残差图--自编', dpi=300, bbox_inches='tight')
plt.show()


