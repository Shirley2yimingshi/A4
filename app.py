import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torchvision
import torchvision.transforms as T
import torch

# ==============================
# 0. 全局配置与风格
# ==============================
st.set_page_config(page_title="Vibe ML Lab: CIFAR Edition", layout="wide")
st.title("🎨 Vibe ML Lab: 从线性回归到卷积模板")

# 辅助函数：加载 CIFAR-10 子集
@st.cache_data
def load_cifar_subset(num_per_class=100):
    transform = T.Compose([T.ToTensor()])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    
    X, y = [], []
    classes = trainset.classes
    for i in range(10):
        idx = np.where(np.array(trainset.targets) == i)[0][:num_per_class]
        for j in idx:
            img, label = trainset[j]
            X.append(img.numpy().flatten())
            y.append(label)
    
    X = np.array(X)
    y = np.array(y)
    images = X.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return X, y, images, classes

X_raw, y_raw, img_raw, class_names = load_cifar_subset()

# ==============================
# 1. 核心算法类
# ==============================

class LinearClassifier:
    """线性分类器（Softmax）"""
    def __init__(self, input_dim=3072, num_classes=10):
        self.W = np.random.randn(input_dim, num_classes) * 0.001

    def fit_with_history(self, X, y, lr=1e-6, epochs=50, method='SGD', momentum=0.9):
        losses = []
        weights_history = []
        v = np.zeros_like(self.W)
        num_train = X.shape[0]
        
        for e in range(epochs):
            # Softmax 损失计算过程演示逻辑
            scores = X @ self.W
            exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            
            loss = -np.mean(np.log(probs[range(num_train), y] + 1e-8))
            losses.append(loss)
            
            # 梯度计算
            dscores = probs
            dscores[range(num_train), y] -= 1
            grad = (X.T @ dscores) / num_train
            
            if method == 'Momentum':
                v = momentum * v - lr * grad
                self.W += v
            else: # SGD
                self.W -= lr * grad
            
            # 记录历史用于优化轨迹可视化（取前两维PCA简化）
            weights_history.append(self.W.copy()[0:2, 0]) 
            
        return losses, np.array(weights_history)

# ==============================
# 2. 侧边栏导航
# ==============================
menu = st.sidebar.radio("实验室模块", [
    "1. Least Squares 回归", 
    "2. KNN 图像检索对比", 
    "3. 线性分类器模板展示", 
    "4. 梯度下降算法可视化"
])

# ------------------------------
# 模块 1: Least Squares Linear Regression
# ------------------------------
if menu == "1. Least Squares 回归":
    st.header("📉 最小二乘法线性回归")
    col1, col2 = st.columns([1, 2])
    with col1:
        noise = st.slider("噪声强度", 0.0, 5.0, 1.5)
        n_points = st.slider("样本量", 10, 500, 100)
    
    X = np.linspace(0, 10, n_points).reshape(-1, 1)
    y = 2.5 * X + 5 + np.random.randn(n_points, 1) * noise
    
    # 闭式解计算: (X^T X)^-1 X^T y
    X_b = np.c_[np.ones((n_points, 1)), X]
    theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    
    with col2:
        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.5, label="采样数据")
        ax.plot(X, X_b @ theta, color='red', label=f"拟合直线: y={theta[1][0]:.2f}x+{theta[0][0]:.2f}")
        ax.legend()
        st.pyplot(fig)

# ------------------------------
# 模块 2: KNN 图像检索与 K 值对比
# ------------------------------
elif menu == "2. KNN 图像检索对比":
    st.header("🔍 CIFAR-10 近邻搜索对比")
    target_idx = st.number_input("输入样本索引 (0-999)", 0, 999, 123)
    k_values = st.multiselect("选择对比的 K 值", [1, 3, 5, 10, 20], default=[1, 5])
    
    query_img = img_raw[target_idx]
    st.image(query_img, caption=f"查询图: {class_names[y_raw[target_idx]]}", width=150)
    
    for k in k_values:
        st.subheader(f"K = {k} 时的检索结果")
        # 计算距离
        dists = np.linalg.norm(X_raw - X_raw[target_idx], axis=1)
        nearest_idx = np.argsort(dists)[1:k+1] # 排除自身
        
        cols = st.columns(k if k < 10 else 10)
        for i, idx in enumerate(nearest_idx[:10]):
            with cols[i]:
                st.image(img_raw[idx], caption=class_names[y_raw[idx]])

# ------------------------------
# 模块 3: 线性分类器模板可视化
# ------------------------------
elif menu == "3. 线性分类器模板展示":
    st.header("🖼️ 线性分类器学到的“模板”")
    st.write("在线性模型 $W^TX$ 中，每一列 $W_i$ 都可以看作是该类别的特征模板。")
    
    lr_c = st.select_slider("学习率", options=[1e-7, 1e-6, 1e-5])
    
    if st.button("开始训练并提取模板"):
        model = LinearClassifier()
        with st.spinner("模型正在“看”图像..."):
            losses, _ = model.fit_with_history(X_raw/255.0, y_raw, lr=lr_c, epochs=200)
        
        st.line_chart(losses)
        
        # 可视化权重模板
        st.subheader("可视化权重矩阵 W (Reshaped to 32x32x3)")
        cols = st.columns(5)
        for i in range(10):
            with cols[i % 5]:
                # 归一化到 0-1 方便显示
                w_img = model.W[:, i].reshape(32, 32, 3)
                w_min, w_max = np.min(w_img), np.max(w_img)
                w_img = (w_img - w_min) / (w_max - w_min)
                st.image(w_img, caption=f"{class_names[i]} 模板", use_container_width=True)

# ------------------------------
# 模块 4: SGD vs Momentum 轨迹对比
# ------------------------------
elif menu == "4. 梯度下降算法可视化":
    st.header("🚀 SGD vs Momentum 优化轨迹对比")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        lr_opt = st.slider("学习率", 0.001, 0.5, 0.1, format="%.3f")
    with col_p2:
        mom_val = st.slider("动量系数", 0.5, 0.99, 0.9)

    # 模拟一个复杂的损失表面 (Himmelblau's function)
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x, y)
    Z = (X**2 + Y - 11)**2 + (X + Y**2 - 7)**2 # 损失函数表面

    def get_grad(p):
        # 这里的梯度是 Himmelblau 函数的解析梯度
        dx = 4*p[0]*(p[0]**2 + p[1] - 11) + 2*(p[0] + p[1]**2 - 7)
        dy = 2*(p[0]**2 + p[1] - 11) + 4*p[1]*(p[0] + p[1]**2 - 7)
        return np.array([dx, dy])

    # 运行优化
    start_p = np.array([-4.0, -4.0])
    
    # SGD
    p_sgd = start_p.copy()
    path_sgd = [p_sgd.copy()]
    for _ in range(50):
        p_sgd -= lr_opt * get_grad(p_sgd)
        path_sgd.append(p_sgd.copy())
        
    # Momentum
    p_mom = start_p.copy()
    path_mom = [p_mom.copy()]
    v = np.zeros(2)
    for _ in range(50):
        v = mom_val * v - lr_opt * get_grad(p_mom)
        p_mom += v
        path_mom.append(p_mom.copy())

    path_sgd = np.array(path_sgd)
    path_mom = np.array(path_mom)

    fig, ax = plt.subplots(figsize=(10, 6))
    cp = ax.contour(X, Y, Z, levels=50, cmap='viridis', alpha=0.3)
    ax.plot(path_sgd[:,0], path_sgd[:,1], 'r-o', label='SGD', markersize=4)
    ax.plot(path_mom[:,0], path_mom[:,1], 'b-o', label='Momentum', markersize=4)
    ax.legend()
    ax.set_title("2D 损失平面上的优化轨迹对比")
    st.pyplot(fig)

    st.markdown("""
    > **Vibe Note**: 
    > - **SGD** 在沟壑处容易震荡，步履蹒跚。
    > - **Momentum** 像带惯性的球，能有效抑制震荡并加速冲向极小值。
    """)

# ==============================
# Footer
# ==============================
st.sidebar.markdown("---")
st.sidebar.caption("Built with ☕ and Vibe Coding principles.")
