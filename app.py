import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torchvision
import torchvision.transforms as T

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
            scores = X @ self.W
            exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            
            loss = -np.mean(np.log(probs[range(num_train), y] + 1e-8))
            losses.append(loss)
            
            dscores = probs
            dscores[range(num_train), y] -= 1
            grad = (X.T @ dscores) / num_train
            
            if method == 'Momentum':
                v = momentum * v - lr * grad
                self.W += v
            else: 
                self.W -= lr * grad
            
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
        noise = st.slider("噪声强度 (Noise)", 0.0, 5.0, 1.5)
        n_points = st.slider("样本量 (N Points)", 10, 500, 100)
    
    X = np.linspace(0, 10, n_points).reshape(-1, 1)
    y = 2.5 * X + 5 + np.random.randn(n_points, 1) * noise
    
    X_b = np.c_[np.ones((n_points, 1)), X]
    theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    
    with col2:
        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.5, label="Sampled Data")
        ax.plot(X, X_b @ theta, color='red', linewidth=2, label=f"Fit: y={theta[1][0]:.2f}x+{theta[0][0]:.2f}")
        ax.legend()
        ax.set_title("Least Squares Linear Regression")
        st.pyplot(fig)

# ------------------------------
# 模块 2: KNN 图像检索与 K 值对比
# ------------------------------
elif menu == "2. KNN 图像检索对比":
    st.header("🔍 CIFAR-10 近邻搜索对比")
    target_idx = st.number_input("输入样本索引 (0-999)", 0, 999, 123)
    k_values = st.multiselect("选择对比的 K 值", [1, 3, 5, 10, 20], default=[1, 5])
    
    query_img = img_raw[target_idx]
    st.image(query_img, caption=f"Query: {class_names[y_raw[target_idx]]}", width=150)
    
    for k in k_values:
        st.subheader(f"K = {k}")
        dists = np.linalg.norm(X_raw - X_raw[target_idx], axis=1)
        nearest_idx = np.argsort(dists)[1:k+1]
        
        cols = st.columns(k if k < 10 else 10)
        for i, idx in enumerate(nearest_idx[:10]):
            with cols[i]:
                st.image(img_raw[idx], caption=class_names[y_raw[idx]])

# ------------------------------
# 模块 3: 线性分类器模板展示
# ------------------------------
elif menu == "3. 线性分类器模板展示":
    st.header("🖼️ 线性分类器学到的“模板”")
    st.markdown("""
    **为什么看起来是糊的？**  
    线性模型无法提取局部特征（如眼睛、轮廓）。它被迫将训练集中同一类别所有图片的像素**叠加平均**。  
    例如：“马”的模板实际上是所有朝左的马和朝右的马叠加在一起，最终形成了一个双头马的模糊斑块。这就是浅层网络的能力极限！
    """)
    
    lr_c = st.select_slider("学习率 (Learning Rate)", options=[1e-7, 1e-6, 1e-5])
    
    if st.button("开始训练并提取模板 (Train & Extract)"):
        model = LinearClassifier()
        with st.spinner("模型正在训练..."):
            losses, _ = model.fit_with_history(X_raw/255.0, y_raw, lr=lr_c, epochs=200)
        
        st.line_chart(losses)
        st.subheader("可视化权重矩阵 W (Reshaped to 32x32x3)")
        
        cols = st.columns(5)
        for i in range(10):
            with cols[i % 5]:
                # 提取权重并归一化
                w_img = model.W[:, i].reshape(32, 32, 3)
                w_min, w_max = np.min(w_img), np.max(w_img)
                w_img = (w_img - w_min) / (w_max - w_min)
                
                # 使用 matplotlib 的 nearest 渲染，保证像素清晰边缘不模糊
                fig, ax = plt.subplots(figsize=(2, 2))
                ax.imshow(w_img, interpolation='nearest')
                ax.axis('off')
                ax.set_title(class_names[i].upper())
                st.pyplot(fig)

# ------------------------------
# 模块 4: SGD vs Momentum 轨迹对比
# ------------------------------
elif menu == "4. 梯度下降算法可视化":
    st.header("🚀 SGD vs Momentum 优化轨迹对比")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        lr_opt = st.slider("学习率 (Learning Rate)", 0.001, 0.020, 0.005, format="%.3f")
    with col_p2:
        mom_val = st.slider("动量系数 (Momentum)", 0.5, 0.99, 0.9)

    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x, y)
    Z = (X**2 + Y - 11)**2 + (X + Y**2 - 7)**2

    def get_grad(p):
        dx = 4*p[0]*(p[0]**2 + p[1] - 11) + 2*(p[0] + p[1]**2 - 7)
        dy = 2*(p[0]**2 + p[1] - 11) + 4*p[1]*(p[0] + p[1]**2 - 7)
        return np.array([dx, dy])

    start_p = np.array([-4.0, -4.0])
    
    p_sgd = start_p.copy()
    path_sgd = [p_sgd.copy()]
    for _ in range(30):
        p_sgd -= lr_opt * get_grad(p_sgd)
        path_sgd.append(p_sgd.copy())
        
    p_mom = start_p.copy()
    path_mom = [p_mom.copy()]
    v = np.zeros(2)
    for _ in range(30):
        v = mom_val * v - lr_opt * get_grad(p_mom)
        p_mom += v
        path_mom.append(p_mom.copy())

    path_sgd = np.array(path_sgd)
    path_mom = np.array(path_mom)

    # 重新设计图表
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 对数等高线，更好地展现深坑的分布
    levels = np.logspace(-0.5, 3.5, 25)
    cp = ax.contour(X, Y, Z, levels=levels, cmap='Blues', alpha=0.6)
    
    # 绘制带箭头的轨迹和粗线
    ax.plot(path_sgd[:,0], path_sgd[:,1], 'r.-', label='SGD Path', linewidth=2.5, markersize=8)
    ax.plot(path_mom[:,0], path_mom[:,1], 'g.-', label='Momentum Path', linewidth=2.5, markersize=8)
    ax.plot(start_p[0], start_p[1], 'ko', label='Start Point', markersize=10, zorder=5) # 黑色大圆点表示起点

    ax.legend(loc='upper right', fontsize=12)
    ax.set_title("Optimization Trajectory on Himmelblau's Function", fontsize=14)
    ax.set_xlabel("Parameter X")
    ax.set_ylabel("Parameter Y")
    ax.grid(True, linestyle='--', alpha=0.5)
    
    st.pyplot(fig)
