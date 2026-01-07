# -*- coding:utf-8 -*-
'''
    @Project   :机器学习--期末作业 
    @FileName  :回归--导包.py
    @Time      :2025/12/31-8:36
    @Author    :张越
'''

# -*- coding:utf-8 -*-

import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pyecharts.charts import Bar
from pyecharts import options as opts

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 加载数据
file_path = r"F:\机器学习--期末作业\SeoulBikeData.csv"
df = pd.read_csv(file_path, encoding='latin1')


# 2. 数据预处理
df = df[df['Functioning Day'] == 'Yes'].copy()
df.drop(columns=['Functioning Day'], inplace=True)
df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
df['Weekday'] = df['Date'].dt.weekday
df['IsWeekend'] = (df['Weekday'] >= 5).astype(int)
df['IsDaytime'] = ((df['Hour'] >= 6) & (df['Hour'] <= 18)).astype(int)

season_map = {'Winter': 0, 'Spring': 1, 'Summer': 2, 'Autumn': 3}
holiday_map = {'No Holiday': 0, 'Holiday': 1}
df['Seasons'] = df['Seasons'].map(season_map)
df['Holiday'] = df['Holiday'].map(holiday_map)
df.drop('Date', axis=1, inplace=True)

X = df.drop('Rented Bike Count', axis=1)
y = df['Rented Bike Count']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)


# 3. 训练模型
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"R²: {r2:.4f}")


# 4. 创建输出目录
output_dir = r"F:\机器学习--期末作业"
os.makedirs(output_dir, exist_ok=True)


# 5. 真实值 vs 预测值
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='#1f77b4', s=10, label='预测点')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=1.5, label='理想预测线 (y=x)')
plt.xlabel('真实租赁数量')
plt.ylabel('预测租赁数量')
plt.title('真实值 vs 预测值')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '真实值与预测值'), dpi=300, bbox_inches='tight')
plt.show()


# 6.残差图
residuals = y_test - y_pred
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.6, color='#ff7f0e', s=10, label='残差')
plt.axhline(0, color='red', linestyle='--', linewidth=1.5, label='零残差线')
plt.xlabel('预测值')
plt.ylabel('残差')
plt.title('残差图')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '残差图'), dpi=300, bbox_inches='tight')
plt.show()

# 7.特征重要性
features = X.columns.tolist()
importances = rf.feature_importances_.tolist()
sorted_pairs = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
sorted_features, sorted_importances = zip(*sorted_pairs)

total_features = len(sorted_features)
default_top_n = min(5, total_features)
range_start = (1 - default_top_n / total_features) * 100  # 默认显示前 N 个（顶部）

bar_chart = (
    Bar(init_opts=opts.InitOpts(width="1200px", height="800px"))
    .add_xaxis(list(sorted_features))
    .add_yaxis(
        series_name="特征重要性",
        y_axis=list(sorted_importances),
        category_gap="40%",
        label_opts=opts.LabelOpts(
            position="inside",
            font_size=12,
            font_weight="bold",
            formatter="{c}"
        ),
        itemstyle_opts=opts.ItemStyleOpts(
            color="#FF69B4"
        )
    )
    .reversal_axis()
    .set_series_opts(label_opts=opts.LabelOpts(position="right"))
    .set_global_opts(
        title_opts=opts.TitleOpts(title="随机森林特征重要性"),
        legend_opts=opts.LegendOpts(is_show=False),
        datazoom_opts=[
            opts.DataZoomOpts(
                orient="vertical",
                is_show=True,
                type_="slider",
                range_start=range_start,
                range_end=100
            ),
            opts.DataZoomOpts(
                orient="vertical",
                type_="inside",
                range_start=range_start,
                range_end=100
            )
        ],
        xaxis_opts=opts.AxisOpts(name="重要性得分"),
        yaxis_opts=opts.AxisOpts(name="特征")
    )
)

bar_chart.render(os.path.join(output_dir, "feature_importance.html"))



