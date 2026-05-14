import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as T

# ==============================
# 0. Global Settings
# ==============================
st.set_page_config(page_title="Vibe ML Lab", layout="wide")
st.title("🎨 Vibe ML Lab: CIFAR-10 Visual Analytics")

# Load CIFAR-10 Subset
@st.cache_data
def load_cifar_subset(num_per_class=100):
    transform = T.Compose([T.ToTensor()])
    # Download might take a moment on first run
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
# 1. Improved Linear Classifier
# ==============================
class LinearClassifier:
    def __init__(self, input_dim=3072, num_classes=10):
        # Improved Init: He Initialization to prevent flat loss curves
        self.W = np.random.randn(input_dim, num_classes) * np.sqrt(2.0 / input_dim)

    def fit_with_history(self, X, y, lr=1e-3, epochs=100, method='SGD', momentum=0.9):
        losses = []
        v = np.zeros_like(self.W)
        num_train = X.shape[0]
        
        for e in range(epochs):
            # Numerical stable Softmax
            scores = X @ self.W
            shift_scores = scores - np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(shift_scores)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            
            # Loss calculation
            loss = -np.mean(np.log(probs[range(num_train), y] + 1e-8))
            losses.append(loss)
            
            # Gradient
            dscores = probs.copy()
            dscores[range(num_train), y] -= 1
            grad = (X.T @ dscores) / num_train
            
            # Update
            if method == 'Momentum':
                v = momentum * v - lr * grad
                self.W += v
            else: 
                self.W -= lr * grad
                
        return losses

# ==============================
# 2. Sidebar Navigation
# ==============================
menu = st.sidebar.radio("Lab Modules", [
    "1. Least Squares Regression", 
    "2. KNN Comparison", 
    "3. Linear Classifier Templates", 
    "4. Optimization Trajectory"
])

# ------------------------------
# Module 1: Least Squares
# ------------------------------
if menu == "1. Least Squares Regression":
    st.header("📉 Least Squares Linear Regression")
    col1, col2 = st.columns([1, 2])
    with col1:
        noise = st.slider("Noise Level", 0.0, 5.0, 1.5)
        n_points = st.slider("N Points", 10, 500, 100)
    
    X = np.linspace(0, 10, n_points).reshape(-1, 1)
    y = 2.5 * X + 5 + np.random.randn(n_points, 1) * noise
    
    X_b = np.c_[np.ones((n_points, 1)), X]
    theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    
    with col2:
        fig, ax = plt.subplots()
        ax.scatter(X, y, alpha=0.5, label="Data")
        ax.plot(X, X_b @ theta, color='red', label=f"Fit: y={theta[1][0]:.2f}x+{theta[0][0]:.2f}")
        ax.set_title("Linear Regression (Least Squares)")
        ax.set_xlabel("X"); ax.set_ylabel("y")
        ax.legend()
        st.pyplot(fig)

# ------------------------------
# Module 2: KNN
# ------------------------------
elif menu == "2. KNN Comparison":
    st.header("🔍 KNN Visual Search Comparison")
    target_idx = st.number_input("Target Sample Index (0-999)", 0, 999, 42)
    k_vals = st.multiselect("Select K values to compare", [1, 3, 5, 10, 20], default=[1, 5])
    
    st.image(img_raw[target_idx], caption=f"Query: {class_names[y_raw[target_idx]]}", width=100)
    
    for k in k_vals:
        st.subheader(f"Results for K = {k}")
        dists = np.linalg.norm(X_raw - X_raw[target_idx], axis=1)
        nearest = np.argsort(dists)[1:k+1]
        
        cols = st.columns(min(k, 10))
        for i, idx in enumerate(nearest[:10]):
            with cols[i]:
                st.image(img_raw[idx], caption=class_names[y_raw[idx]])

# ------------------------------
# Module 3: Linear Classifier & Templates
# ------------------------------
elif menu == "3. Linear Classifier Templates":
    st.header("🖼️ Training Visualization & Weights")
    
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        # Increased LR range to ensure the curve isn't a flat line
        lr = st.select_slider("Learning Rate", options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2])
    with col_opt2:
        opt_method = st.selectbox("Optimizer", ["SGD", "Momentum"])
    
    if st.button("Start Training"):
        model = LinearClassifier()
        with st.spinner("Training on CIFAR-10..."):
            # Normalize to [0, 1]
            loss_hist = model.fit_with_history(X_raw/255.0, y_raw, lr=lr, epochs=200, method=opt_method)
        
        # Plot Loss Curve
        fig_loss, ax_loss = plt.subplots(figsize=(8, 3))
        ax_loss.plot(loss_hist, color='#1f77b4', linewidth=2)
        ax_loss.set_title("Training Loss Curve (Cross Entropy)")
        ax_loss.set_xlabel("Epochs"); ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.3)
        st.pyplot(fig_loss)
        
        st.subheader("Learned Class Templates (Weights Visualization)")
        st.info("Note: These 'blurry' images represent the global template for each class.")
        
        cols = st.columns(5)
        for i in range(10):
            with cols[i % 5]:
                # Reshape and Normalize Weights for display
                w_img = model.W[:, i].reshape(32, 32, 3)
                w_min, w_max = np.min(w_img), np.max(w_img)
                w_img = (w_img - w_min) / (w_max - w_min)
                
                fig_w, ax_w = plt.subplots()
                # 'nearest' interpolation ensures sharp pixels
                ax_w.imshow(w_img, interpolation='nearest')
                ax_w.axis('off')
                ax_w.set_title(class_names[i].upper())
                st.pyplot(fig_w)

# ------------------------------
# Module 4: Optimization
# ------------------------------
elif menu == "4. Optimization Trajectory":
    st.header("🚀 SGD vs Momentum Trajectory")
    
    c1, c2 = st.columns(2)
    with c1:
        lr_opt = st.slider("Step Size (LR)", 0.001, 0.02, 0.005, format="%.3f")
    with c2:
        mom_opt = st.slider("Momentum Coeff", 0.5, 0.99, 0.9)

    # Himmelblau Function Surface
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x, y)
    Z = (X**2 + Y - 11)**2 + (X + Y**2 - 7)**2

    def get_grad(p):
        dx = 4*p[0]*(p[0]**2 + p[1] - 11) + 2*(p[0] + p[1]**2 - 7)
        dy = 2*(p[0]**2 + p[1] - 11) + 4*p[1]*(p[0] + p[1]**2 - 7)
        return np.array([dx, dy])

    start_p = np.array([-4.0, -4.0])
    
    # Path calculation
    def run_opt(method):
        p = start_p.copy()
        path = [p.copy()]
        v = np.zeros(2)
        for _ in range(40):
            grad = get_grad(p)
            if method == 'Momentum':
                v = mom_opt * v - lr_opt * grad
                p += v
            else:
                p -= lr_opt * grad
            path.append(p.copy())
        return np.array(path)

    path_sgd = run_opt('SGD')
    path_mom = run_opt('Momentum')

    fig_opt, ax_opt = plt.subplots(figsize=(10, 6))
    # Using Log color scale for better contrast on the surface
    levels = np.logspace(0, 3.5, 20)
    ax_opt.contour(X, Y, Z, levels=levels, cmap='viridis', alpha=0.4)
    
    ax_opt.plot(path_sgd[:,0], path_sgd[:,1], 'r-o', label='SGD Path', markersize=4, linewidth=1.5)
    ax_opt.plot(path_mom[:,0], path_mom[:,1], 'b-s', label='Momentum Path', markersize=4, linewidth=1.5)
    ax_opt.plot(start_p[0], start_p[1], 'ko', markersize=10, label='Start Point')
    
    ax_opt.set_title("Optimization Trajectory Comparison")
    ax_opt.set_xlabel("Parameter 1"); ax_opt.set_ylabel("Parameter 2")
    ax_opt.legend()
    st.pyplot(fig_opt)

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Shirley's CV Project | May 2026")
