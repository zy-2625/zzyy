import matplotlib.pyplot as plt
import numpy as np

# 全局配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 300

# 指标数据
metrics = {
    '模型': ['自编线性回归', 'sklearn随机森林'],
    'MSE': [178972.20, 31239.63],
    'MAE': [326.13, 101.47],
    'R²': [0.5537, 0.9221]
}

# 调整画布尺寸
plt.figure(figsize=(16, 7))
colors = {
    'MSE': '#2E8B57',
    'MAE': '#FF7F50',
    'R2_lr': '#9370DB',
    'R2_rf': '#FF69B4'
}

# 子图1：MSE和MAE对比（左）
ax1 = plt.subplot(1, 2, 1)
x = np.arange(len(metrics['模型']))
width = 0.35

# 绘制柱状图
bars1 = ax1.bar(x - width/2, metrics['MSE'], width, label='MSE (均方误差)',
                color=colors['MSE'], alpha=0.8, edgecolor='black', linewidth=0.8)
bars2 = ax1.bar(x + width/2, metrics['MAE'], width, label='MAE (平均绝对误差)',
                color=colors['MAE'], alpha=0.8, edgecolor='black', linewidth=0.8)

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
             f'{height:.0f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
for bar in bars2:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 8,
             f'{height:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

# 子图1样式
ax1.set_xlabel('模型', fontsize=14, fontweight='bold')
ax1.set_ylabel('误差值', fontsize=14, fontweight='bold')
ax1.set_title('模型误差指标对比（MSE/MAE）', fontsize=16, fontweight='bold', pad=20)
ax1.set_xticks(x)  # 显式设置x轴刻度位置（FixedLocator）
ax1.set_xticklabels(metrics['模型'], fontsize=13)
ax1.legend(loc='upper right', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.5, axis='y')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.tick_params(axis='both', labelsize=12)

# 子图2：R²对比（右）
ax2 = plt.subplot(1, 2, 2)
# 显式设置x轴刻度位置（解决FixedFormatter警告）
x2 = np.arange(len(metrics['模型']))
ax2.set_xticks(x2)  # 先设置刻度位置，再设置标签
ax2.set_xticklabels(metrics['模型'], fontsize=13)

# 绘制R²柱状图
bars3 = ax2.bar(x2, metrics['R²'],  # 使用x2而非直接用模型名，匹配刻度
                color=[colors['R2_lr'], colors['R2_rf']],
                alpha=0.8, edgecolor='black', linewidth=0.8, width=0.5)

# 添加R²数值标签
for i, (bar, v) in enumerate(zip(bars3, metrics['R²'])):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
             f'R2 = {v:.4f}', ha='center', va='bottom', fontsize=13, fontweight='bold')

# 子图2样式
ax2.set_xlabel('模型', fontsize=14, fontweight='bold')
ax2.set_ylabel('R2值（决定系数）', fontsize=14, fontweight='bold')
ax2.set_title('模型拟合效果对比（R2）', fontsize=16, fontweight='bold', pad=20)
ax2.set_ylim(0, 1.1)
ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.tick_params(axis='both', labelsize=12)

# 全局标题
plt.suptitle('首尔共享单车租赁预测模型 - 评估指标对比', fontsize=18, fontweight='bold', y=1.03)

# 调整子图间距
plt.tight_layout(rect=[0, 0, 1, 0.97])

# 保存高清图片
plt.savefig('模型对比汇总图.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()