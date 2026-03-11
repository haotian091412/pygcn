import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# 设置风格
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
optimizers = ['Adam', 'SGD', 'RMSprop', 'Adagrad']
data = {}

for opt in optimizers:
    with open(f'history_{opt}.json', 'r') as f:
        data[opt] = json.load(f)

# 提取数据
epochs = data['Adam']['epochs']
results = []

for opt in optimizers:
    results.append({
        'optimizer': opt,
        'loss_train': data[opt]['loss_train'],
        'loss_val': data[opt]['loss_val'],
        'acc_train': data[opt]['acc_train'],
        'acc_val': data[opt]['acc_val'],
        'acc_test': data[opt]['acc_test'],
        'total_time': data[opt]['total_time']
    })

# 1. Matplotlib 可视化
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('GCN不同优化器训练对比', fontsize=16, y=0.95)

# 训练Loss
ax = axes[0, 0]
for res in results:
    ax.plot(epochs, res['loss_train'], label=res['optimizer'], linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss')
ax.set_title('训练Loss变化')
ax.legend()
ax.grid(True, alpha=0.3)

# 验证Loss
ax = axes[0, 1]
for res in results:
    ax.plot(epochs, res['loss_val'], label=res['optimizer'], linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Loss')
ax.set_title('验证Loss变化')
ax.legend()
ax.grid(True, alpha=0.3)

# 训练准确率
ax = axes[1, 0]
for res in results:
    ax.plot(epochs, res['acc_train'], label=res['optimizer'], linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Accuracy')
ax.set_title('训练准确率变化')
ax.legend()
ax.grid(True, alpha=0.3)

# 验证准确率
ax = axes[1, 1]
for res in results:
    ax.plot(epochs, res['acc_val'], label=res['optimizer'], linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Accuracy')
ax.set_title('验证准确率变化')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('optimizer_comparison_matplotlib.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Seaborn 可视化
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('GCN不同优化器训练对比 (Seaborn)', fontsize=16, y=0.95)

# 准备DataFrame
df_list = []
for res in results:
    for epoch, lt, lv, at, av in zip(epochs, res['loss_train'], res['loss_val'], 
                                     res['acc_train'], res['acc_val']):
        df_list.append({
            'epoch': epoch,
            'optimizer': res['optimizer'],
            'loss_train': lt,
            'loss_val': lv,
            'acc_train': at,
            'acc_val': av
        })
df = pd.DataFrame(df_list)

# 训练Loss
ax = axes[0, 0]
sns.lineplot(data=df, x='epoch', y='loss_train', hue='optimizer', ax=ax, linewidth=2)
ax.set_title('训练Loss变化')
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss')

# 验证Loss
ax = axes[0, 1]
sns.lineplot(data=df, x='epoch', y='loss_val', hue='optimizer', ax=ax, linewidth=2)
ax.set_title('验证Loss变化')
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Loss')

# 训练准确率
ax = axes[1, 0]
sns.lineplot(data=df, x='epoch', y='acc_train', hue='optimizer', ax=ax, linewidth=2)
ax.set_title('训练准确率变化')
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Accuracy')

# 验证准确率
ax = axes[1, 1]
sns.lineplot(data=df, x='epoch', y='acc_val', hue='optimizer', ax=ax, linewidth=2)
ax.set_title('验证准确率变化')
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Accuracy')

plt.tight_layout()
plt.savefig('optimizer_comparison_seaborn.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. Plotly 交互式可视化
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('训练Loss变化', '验证Loss变化', '训练准确率变化', '验证准确率变化'),
    horizontal_spacing=0.1,
    vertical_spacing=0.15
)

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for i, res in enumerate(results):
    # 训练Loss
    fig.add_trace(
        go.Scatter(x=epochs, y=res['loss_train'], name=res['optimizer'],
                   line=dict(color=colors[i], width=2),
                   legendgroup=res['optimizer']),
        row=1, col=1
    )
    
    # 验证Loss
    fig.add_trace(
        go.Scatter(x=epochs, y=res['loss_val'], name=res['optimizer'],
                   line=dict(color=colors[i], width=2),
                   legendgroup=res['optimizer'], showlegend=False),
        row=1, col=2
    )
    
    # 训练准确率
    fig.add_trace(
        go.Scatter(x=epochs, y=res['acc_train'], name=res['optimizer'],
                   line=dict(color=colors[i], width=2),
                   legendgroup=res['optimizer'], showlegend=False),
        row=2, col=1
    )
    
    # 验证准确率
    fig.add_trace(
        go.Scatter(x=epochs, y=res['acc_val'], name=res['optimizer'],
                   line=dict(color=colors[i], width=2),
                   legendgroup=res['optimizer'], showlegend=False),
        row=2, col=2
    )

fig.update_layout(
    height=800,
    width=1200,
    title_text='GCN不同优化器训练对比 (Plotly交互式)',
    title_x=0.5,
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

fig.update_xaxes(title_text="Epoch", row=1, col=1)
fig.update_xaxes(title_text="Epoch", row=1, col=2)
fig.update_xaxes(title_text="Epoch", row=2, col=1)
fig.update_xaxes(title_text="Epoch", row=2, col=2)

fig.update_yaxes(title_text="Training Loss", row=1, col=1)
fig.update_yaxes(title_text="Validation Loss", row=1, col=2)
fig.update_yaxes(title_text="Training Accuracy", row=2, col=1)
fig.update_yaxes(title_text="Validation Accuracy", row=2, col=2)

fig.write_html('optimizer_comparison_plotly.html')

# 4. 训练时间和最终性能对比
final_results = []
for res in results:
    final_results.append({
        'optimizer': res['optimizer'],
        'final_train_loss': res['loss_train'][-1],
        'final_val_loss': res['loss_val'][-1],
        'final_train_acc': res['acc_train'][-1],
        'final_val_acc': res['acc_val'][-1],
        'test_acc': res['acc_test'],
        'total_time': res['total_time']
    })

final_df = pd.DataFrame(final_results)
print("=" * 80)
print("各优化器最终性能对比:")
print("=" * 80)
print(final_df.to_string(index=False))
print("=" * 80)

# 绘制性能对比图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 测试准确率
sns.barplot(data=final_df, x='optimizer', y='test_acc', ax=ax1, palette='viridis')
ax1.set_title('各优化器测试准确率')
ax1.set_ylabel('Test Accuracy')
ax1.set_ylim(0, 1)
for i, v in enumerate(final_df['test_acc']):
    ax1.text(i, v + 0.01, f'{v:.4f}', ha='center')

# 训练时间
sns.barplot(data=final_df, x='optimizer', y='total_time', ax=ax2, palette='magma')
ax2.set_title('各优化器训练时间')
ax2.set_ylabel('Training Time (seconds)')
for i, v in enumerate(final_df['total_time']):
    ax2.text(i, v + 0.01, f'{v:.4f}s', ha='center')

plt.tight_layout()
plt.savefig('optimizer_performance_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. 综合评分 (准确率越高越好，时间越短越好)
# 归一化处理
max_acc = final_df['test_acc'].max()
min_time = final_df['total_time'].min()

final_df['acc_score'] = final_df['test_acc'] / max_acc
final_df['time_score'] = min_time / final_df['total_time']
final_df['composite_score'] = 0.7 * final_df['acc_score'] + 0.3 * final_df['time_score']

print("\n" + "=" * 80)
print("各优化器综合评分:")
print("=" * 80)
print(final_df[['optimizer', 'test_acc', 'total_time', 'acc_score', 'time_score', 'composite_score']].to_string(index=False))
print("=" * 80)

# 找出最佳优化器
best_idx = final_df['composite_score'].idxmax()
best_optimizer = final_df.loc[best_idx, 'optimizer']
best_score = final_df.loc[best_idx, 'composite_score']

print(f"\n\033[1;32m最佳优化器: {best_optimizer}, 综合评分: {best_score:.4f}\033[0m")
print("\n推荐理由:")
print(f"- 测试准确率: {final_df.loc[best_idx, 'test_acc']:.4f}")
print(f"- 训练时间: {final_df.loc[best_idx, 'total_time']:.4f}秒")
