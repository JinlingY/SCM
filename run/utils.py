import numpy as np
from scipy.stats import t
from numpy.linalg import pinv
import numpy as np
#import sergio  # 假设模块为 sergio
import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp
from typing import Tuple, List
import os
import scanpy as sc
import GEOparse
import pandas as pd
from tqdm import tqdm
from anndata import AnnData
from sergio.sergio import sergio
import inspect
from scipy.linalg import expm
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.signal import savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess
import random as random
import matplotlib.cm as cm
##1 Sergio simulate single-cell datasets
def expand_MRs(input_file, new_states=7):
    """
    将 differentiation_input_MRs.txt 中的 MR 状态列从 N 个扩展为 new_states 个（线性插值）
    
    参数:
        input_file : str
            原始 MR 文件路径，例如 'differentiation_input_MRs.txt'
        output_file : str
            新文件输出路径，例如 'differentiation_input_MRs_7state.txt'
        new_states : int
            目标状态数（默认为 7）
            
    输出:
        生成扩展后的 MR 文件，可直接用于 SERGIO 仿真
    """
    import numpy as np
    import pandas as pd

    # 读取 MR 文件
    mr = pd.read_csv(input_file, header=None)
    mr_id = mr.iloc[:, 0].values
    mr_values = mr.iloc[:, 1:].values  # 原始状态值矩阵

    num_old_states = mr_values.shape[1]
    old_x = np.linspace(0, 1, num_old_states)
    new_x = np.linspace(0, 1, new_states)

    # 对每一行进行线性插值
    mr_interp = np.array([
        np.interp(new_x, old_x, row) for row in mr_values
    ])

    # 合并ID列
    mr_new = pd.DataFrame(np.column_stack([mr_id, mr_interp]))
    return mr_new

def generate_sergio_dynamics(bMat, input_file_taregts, input_file_regs, control_stage=0, 
                             num_genes=100, num_bins=7, num_cells=300,
                             noise_params=0.8, decays=0.8, sampling_state=1,
                             noise_params_splice=0.2, splice_ratio=2, shared_coop_state=2):
    """
    用 Sergio 仿真 7-stage differentiation dynamics，
    并生成 Control (稳定态) 与 TC (动态发育过程) 两类数据。
    
    参数：
        control_stage : int
            控制组取自第几个发育阶段（默认第 0 个）
        num_genes : int
            基因数量
        num_bins : int
            分化阶段数（例如 7）
        num_cells : int
            每个阶段的细胞数
        noise_params, decays, splice_ratio, 等等:
            Sergio 模型参数

    返回：
        Control : ndarray, shape = (num_cells, num_genes)
        TC : ndarray, shape = (num_bins, num_cells, num_genes)
    """

    # === Step 2: 初始化 Sergio 模型 ===
    sim = sergio(
        number_genes=num_genes,
        number_bins=num_bins,
        number_sc=num_cells,
        noise_params=noise_params,
        decays=decays,
        sampling_state=sampling_state,
        noise_params_splice=noise_params_splice,
        noise_type='dpd',
        dynamics=True,
        bifurcation_matrix=bMat,
        splice_ratio=splice_ratio
    )

    # === Step 3: 构建 GRN 结构 ===
    sim.build_graph(
        input_file_taregts=input_file_taregts,
        input_file_regs=input_file_regs,
        shared_coop_state=shared_coop_state
    )

    # === Step 4: 动态仿真 ===
    sim.simulate_dynamics()
    exprU, exprS = sim.getExpressions_dynamics()

    # === Step 5: 整理结果 ===
    exprU_clean = np.concatenate(exprU, axis=1)
    exprS_clean = np.concatenate(exprS, axis=1)
    expr_clean_dif = exprU_clean + exprS_clean   # 总表达矩阵

    # 每个阶段的细胞数
    stage_size = num_cells
    num_stages = num_bins
    num_genes = expr_clean_dif.shape[0]

    # === Step 6: 拆分为阶段数据 ===
    stage_data = np.array([
        expr_clean_dif[:, i*stage_size:(i+1)*stage_size].T  # shape: (cells, genes)
        for i in range(num_stages)
    ])  # shape = (stage, sample, genes)

    # === Step 7: Control 和 TC ===
    Control = stage_data[control_stage, :, :]   # (sample, N)
    TC = stage_data                            # (stage, sample, N)

    return TC, Control, expr_clean_dif,sim

def parse_grn_file(filepath):
    edges = []  # 保存 regulator → target 的边信息
    max_gene_id = 0

    with open(filepath, 'r') as f:
        for line in f:
            if not line.strip():
                continue  # 跳过空行

            parts = line.strip().split(',')
            parts = [p.strip() for p in parts]
            parts = list(map(float, parts))  # 文件可能为 float

            target = int(parts[0])
            num_reg = int(parts[1])

            # 位置解析
            reg_start = 2
            reg_end = 2 + num_reg
            K_start = reg_end
            K_end = K_start + num_reg
            Hill_start = K_end
            Hill_end = Hill_start + num_reg

            regulators = list(map(int, parts[reg_start:reg_end]))
            Ks = parts[K_start:K_end]
            Hills = parts[Hill_start:Hill_end]

            # 保存 edge 信息
            for r, k, h in zip(regulators, Ks, Hills):
                edges.append([r, target, k, h])
                max_gene_id = max(max_gene_id, r, target)

    num_genes = max_gene_id + 1

    # adjacency matrix
    adj = np.zeros((num_genes, num_genes))
    adj_k = np.zeros((num_genes, num_genes))

    for r, t, k, h in edges:
        adj[int(r)-1, int(t)-1] = 1  # 或设为 1，如果你只要拓扑结构 
        adj_k[int(r)-1, int(t)-1] = k

    # edge dataframe
    edge_df = pd.DataFrame(edges, columns=["regulator_id", "target_id", "K", "Hill"])

    return adj, adj_k, edge_df

def logistic_3_system2(noise, betaxy, betaxz, betayx, betayz, betazx, betazy, alpha, num_steps):
    # 初始化变量Y和X
    rx=alpha *3.7; ry= 3.72; rw=3.78
    Y = np.empty(num_steps)
    X = np.empty(num_steps)
    Z = np.empty(num_steps)
    # 设置初始值
    X[0] = 0.4
    Y[0] = 0.4
    Z[0] = 0.4
    data0=np.zeros((num_steps, 3))
    for j in range(1, num_steps):
        # 计算X和Y的更新值
        X[j] = X[j-1] * (rx - rx * X[j-1]- betaxy * Y[j-1]- betaxz * Z[j-1]) + np.random.normal(0, noise)
        Y[j] = Y[j-1] * (ry - ry * Y[j-1]- betayx * X[j-1]- betayz * Z[j-1]) + np.random.normal(0, noise)
        Z[j] = Z[j-1] * (rw - rw * Z[j-1]- betazx * X[j-1]- betazy * Y[j-1]) + np.random.normal(0, noise)
    
    data0[:,0]=X;data0[:,1]=Y;data0[:,2]=Z
    return data0

def logistic_8_system( noise, beta, num_steps):
    r=np.array([3.9, 3.5, 3.62, 3.75, 3.65, 3.72, 3.57, 3.68])
    data0=np.zeros((num_steps, 8))
    # 初始化变量Y和X
    X1 = np.empty(num_steps);X2 = np.empty(num_steps);X3 = np.empty(num_steps);X4 = np.empty(num_steps)
    X5 = np.empty(num_steps);X6 = np.empty(num_steps);X7 = np.empty(num_steps);X8 = np.empty(num_steps)
    # 设置初始值
    X1[0] = 0.4;X2[0] = 0.4;X3[0] = 0.4;X4[0] = 0.4;X5[0] = 0.4;X6[0] = 0.4;X7[0] = 0.4;X8[0] = 0.4
    for j in range(1, num_steps):
        # 计算X和Y的更新值
        X1[j] = X1[j-1] * (r[0] - r[0] * X1[j-1]) + np.random.normal(0, noise)
        X2[j] = X2[j-1] * (r[1] - r[1] * X2[j-1]) + np.random.normal(0, noise)
        X3[j] = X3[j-1] * (r[2] - r[2] * X3[j-1]- beta * X1[j-1]- beta * X2[j-1]) + np.random.normal(0, noise)
        X4[j] = X4[j-1] * (r[3] - r[3] * X4[j-1]- beta * X2[j-1]) + np.random.normal(0, noise)
        X5[j] = X5[j-1] * (r[4] - r[4] * X5[j-1]- beta * X3[j-1]) + np.random.normal(0, noise)
        X6[j] = X6[j-1] * (r[5] - r[5] * X6[j-1]- beta * X3[j-1]) + np.random.normal(0, noise)
        X7[j] = X7[j-1] * (r[6] - r[6] * X7[j-1]- beta * X6[j-1]) + np.random.normal(0, noise)
        X8[j] = X8[j-1] * (r[7] - r[7] * X8[j-1]- beta * X6[j-1]) + np.random.normal(0, noise)
    data0[:,0]=X1;data0[:,1]=X2;data0[:,2]=X3;data0[:,3]=X4
    data0[:,4]=X5;data0[:,5]=X6;data0[:,6]=X7;data0[:,7]=X8
    return data0


def simu_henon_9v_1(alpha, n_iter, noise, xs0=None, xs1=None):
    """
    perform the simulation of 9-variable Henon system.

    Parameters
    ----------
    xs0: vector or 1d array
        nine initial x0
    xs1: vector or 1d array
        nine initial x1
    alpha: float
        parameter of henon system
    n_iter: int
        maximal number of iteration
    noise: float
        noise intensity

    Returns
    -------
    sim_array: 2d array
        simulated output array
    """
    n_known = 2
    n_feature = 9

    if xs0 is None:
        xs0 = np.arange(0.1, 1., 0.1)
    x1_0, x2_0, x3_0, x4_0, x5_0, x6_0, x7_0, x8_0, x9_0 = xs0

    if xs1 is None:
        xs1 = np.arange(0.9, 0., -0.1)
    x1_1, x2_1, x3_1, x4_1, x5_1, x6_1, x7_1, x8_1, x9_1 = xs1

    sim_array = np.zeros((n_iter + n_known, n_feature))
    sim_array[0] = xs0
    sim_array[1] = xs1
    for i in range(n_known, n_iter + n_known):
        x1 = 1.4 - x1_1 ** 2 + 0.3 * x1_0 + np.random.normal(0, noise)
        #x9 = 1.4 - x9_1 ** 2 + 0.3 * x9_0 + np.random.normal(0, noise)
        x2 = 1.4 - (0.5 * alpha * (x1_1 ) + (1.0 - alpha) * x2_1) ** 2 + \
             0.3 * x2_0 + np.random.normal(0, noise)
        x3 = 1.4 - (0.5 * alpha * (x2_1 ) + (1.0 - alpha) * x3_1) ** 2 + \
             0.3 * x3_0 + np.random.normal(0, noise)
        x4 = 1.4 - (0.5 * alpha * (x3_1 ) + (1.0 - alpha) * x4_1) ** 2 + \
             0.3 * x4_0 + np.random.normal(0, noise)
        x5 = 1.4 - (0.5 * alpha * (x4_1 ) + (1.0 - alpha) * x5_1) ** 2 + \
             0.3 * x5_0 + np.random.normal(0, noise)
        x6 = 1.4 - (0.5 * alpha * (x5_1 ) + (1.0 - alpha) * x6_1) ** 2 + \
             0.3 * x6_0 + np.random.normal(0, noise)
        x7 = 1.4 - (0.5 * alpha * (x6_1 ) + (1.0 - alpha) * x7_1) ** 2 + \
             0.3 * x7_0 + np.random.normal(0, noise)
        x8 = 1.4 - (0.5 * alpha * (x7_1 ) + (1.0 - alpha) * x8_1) ** 2 + \
             0.3 * x8_0 + np.random.normal(0, noise)
        x9 = 1.4 - (0.5 * alpha * (x8_1 ) + (1.0 - alpha) * x9_1) ** 2 + \
             0.3 * x9_0 + np.random.normal(0, noise)
        #x9 = 1.4 - x9_1 ** 2 + 0.3 * x9_0 + np.random.normal(0, noise)
        sim_array[i] = [x1, x2, x3, x4, x5, x6, x7, x8, x9]
        x1_0, x2_0, x3_0, x4_0, x5_0, x6_0, x7_0, x8_0, x9_0 = \
            x1_1, x2_1, x3_1, x4_1, x5_1, x6_1, x7_1, x8_1, x9_1
        x1_1, x2_1, x3_1, x4_1, x5_1, x6_1, x7_1, x8_1, x9_1 = \
            x1, x2, x3, x4, x5, x6, x7, x8, x9
        
    return sim_array


##2 Lorenz-sol-single
def lorenz_system(t, state, sigma, rho, beta):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]

def generate_lorenz_dataset(
    N: int = 3,
    sample_num: int = 40,
    stage: int = 40,
    stage0: int = 40,
    sigma: float = 10.0,
    beta: float = 8/3,
    t_short: float = 0.07,
    t_long: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, List[complex]]:
    # 初始化
    r_values = np.linspace(0.1, 28, stage)
    Control = np.zeros((stage0, N))
    TC = np.zeros((stage, sample_num, N))
    Z = []
    t_eval = np.linspace(0, t_short, sample_num)
    t_eval1 = np.linspace(0, t_long, sample_num)

    # 主循环
    for t, r in enumerate(r_values):
        # --- 第一阶段：短时间积分 ---
        
        sol1 = solve_ivp(lorenz_system, [0, t_short], [1, 1, 1],
                         args=(sigma, r, beta), t_eval=t_eval)
        L1 = sol1.y.T  # shape = (sample_num, 3)

        # --- 第二阶段：长时间积分 ---
        sol2 = solve_ivp(lorenz_system, [0, t_long], L1[-1],
                         args=(sigma, r, beta), t_eval=t_eval1)
        L2 = sol2.y.T  # shape = (M, 3)

        # --- 存储 ---
        Control[t, :] = np.mean(L1[:, :3], axis=0)
        #TC[t, :, :] = L1[:, :3]
        TC[t, :, :] = L1[:sample_num, :3]

        # --- 检测 x-y 零交叉 ---
        D = L2[:, 1] - L2[:, 0]
        for k in range(1, len(D)):
            if D[k - 1] * D[k] <= 0:
                y_cross = (L2[k, 0] * L2[k - 1, 1] - L2[k - 1, 0] * L2[k, 1]) / (D[k] - D[k - 1])
                Z.append(r + abs(y_cross) * 1j)
    all_data = TC.reshape(TC.shape[0]*TC.shape[1], 3)

    # 截取控制阶段
    #Control = TC[0, :, :]#
    Control = Control[:stage0, :]

    return TC, Control, all_data, Z

##Lorenz -3 variabels
# 2.1 Lorenz
def RK4(func, X0, sets,dx):
    """
    Runge Kutta 4 solver.
    """
    n_x, dt, n_data, h, beta, A, sigma,a,b,c = sets
    func_sets = (n_x, dt, n_data, h, beta, A, sigma,a,b,c)
    X  = np.zeros([n_data, len(X0)])
    X[0] = X0
    ti = 0
    for i in range(n_data-1):
        k1 = func(X[i], ti, func_sets, dx)
        k2 = func(X[i] + dt/2. * k1, ti + dt/2., func_sets, dx)
        k3 = func(X[i] + dt/2. * k2, ti + dt/2., func_sets, dx)
        k4 = func(X[i] + dt    * k3, ti + dt, func_sets, dx)
        X[i+1] = X[i] + dt / 6. * (k1 + 2. * k2 + 2. * k3 + k4)
        ti += dt
    return X
def coupled_Lorenz1(x, t, sets, dx=0.0):
    n_x, h, c, A, sigma = sets
    r = np.zeros_like(x)
    noise = np.random.normal(0, sigma, size=3*n_x)

    xs = x[0::3]
    ys = x[1::3]
    zs = x[2::3]

    for k in range(n_x):
        xk, yk, zk = xs[k], ys[k], zs[k]

        # 正确耦合项: Σ A[k,j] (x_j - x_k)
        coupling = c * A[k] @ (xs - xk)

        dxdt = 10*(yk - xk) + coupling + dx + noise[3*k]
        dydt = xk * (28*(1+h[k]) - zk) - yk + noise[3*k+1]
        dzdt = xk*yk - (8/3)*zk + noise[3*k+2]

        r[3*k:3*k+3] = [dxdt, dydt, dzdt]

    return r
def coupled_Lorenz(x, t, sets, dx):
#     Lorenz system is time-invariant, no need to use the input t
    n_x, dt, n_data, h, beta, A, sigma,a,b,c = sets
    r = np.zeros(x.shape) 
    noise = np.random.normal(loc=0, scale=sigma, size=3*n_x)
    for k in range(n_x):
        if k ==0:
            r[k*3+0]= a*(x[k*3+0]-x[k*3+1]) -beta*A[k]@(x[0::3]-x[k*3+0]) + noise[0+k*3]+dx
        else:
            r[k*3+0]= a*(x[k*3+0]-x[k*3+1]) -beta*A[k]@(x[0::3]-x[k*3+0]) + noise[0+k*3]
        #r[k*3+0]= a*(x[k*3+0]-x[k*3+1]) -beta*(A[k,0]*x[0]+A[k,1]*x[3]+A[k,2]*x[6]) + noise[0+k*3]
        r[k*3+1]= b*(1+h[k])*x[k*3+0]-x[k*3+1] - x[k*3+0]*x[k*3+2] + noise[1+k*3]
        r[k*3+2]= c*x[k*3+2]+x[k*3+0]*x[k*3+1] + noise[2+k*3]
    return r


def gen_data_norm(n_x, A, n_data, stage0, dx=0.01, beta = 0.3, sigma_dyn = 0, sigma_obs = 0, dt = 0.01):
    h  = 2*(np.random.rand(n_x)-0.5)*0.06
    a=-10; b=28; c=-8/3
    setting = (n_x, dt, n_data, h, beta, A, sigma_dyn,a, b, c)
    u0 = np.array([7.432487609628195, 10.02071718705213, 29.62297428638419])
    x0 = u0 + np.random.random((n_x,3))*1
    #u0 = np.array([5.0, 8.0, 25.0])  # Lorenz attractor 的中心区域
    #x0 = u0 + (np.random.rand(n_x, 3) - 0.5) * 10

#     X = gen_data(setting, x0)
    X = RK4(coupled_Lorenz, x0.flatten(), setting, dx)
    X1 = RK4(coupled_Lorenz, x0.flatten(), setting, dx)
    
    #q1 = np.percentile(X, 25, interpolation='midpoint', axis=0)
    #q2 = np.percentile(X, 50, interpolation='midpoint', axis=0)
    #q3 = np.percentile(X, 75, interpolation='midpoint', axis=0)

    #X = (X - q2)/(q3 - q1)
    
    #if sigma_obs != 0:
    #    noise_obs = np.random.normal(loc=0, scale=sigma_obs, size=X.shape)
    #    X += noise_obs
    indices = np.arange(0, n_x * 3, 3)  # 生成索引 [0, 3, 6, ...] 直到 (n-1)*3
    data = X[:, indices]
    #data=X[:,[0,3,6]]
    #data = np.column_stack((
    #X[:, 0:3].reshape(-1),   # 第 1-3 列
    #X[:, 3:6].reshape(-1),   # 第 4-6 列
    #X[:, 6:9].reshape(-1) ))   # 第 7-9 列
    TC=data.reshape(data.shape[0], 1, data.shape[1])
    Control= X1[:, indices][:stage0,:]
    return TC, Control,data

def generate_coupled_lorenz_dataset(N, A, sample_num= 40,stage = 40,stage0= 40,beta = 0.3, sigma_dyn= 0.01,dt= 0.01,dx= 0.0) -> Tuple[np.ndarray, np.ndarray, List[complex]]:
    """
    生成耦合Lorenz数据，输出与标准Lorenz数据一致：
    TC: 随耦合强度变化的时间序列数据 [stage, sample_num, N]
    Control: 初始阶段平均值 [stage0, N]
    Z: 分叉检测辅助点（以复数形式记录）
    """
    b_values = np.linspace(0.1, 28, stage)
    # 初始化输出
    Control = np.zeros((sample_num, N))
    TC = np.zeros((stage, sample_num, N))
    Z = []
    for t, b in enumerate(b_values):
        print("t:",t)
        print("b:",b)
        # 初始化系统
        h = 2 * (np.random.rand(N) - 0.5) * 0.06
        a=-10; c=-8/3
        setting = (N, dt, sample_num, h, beta, A, sigma_dyn,a, b, c)

        # 初始状态
        u0 = np.array([7.432487609628195, 10.02071718705213, 29.62297428638419])
        x0 = u0 + np.random.random((N, 3)) * 0.3

        # 时间演化
        X = RK4(coupled_Lorenz, x0.flatten(), setting, dx)

        # 每个节点取x分量作为代表
        indices = np.arange(0, N * 3, 3)
        data_t = X[:, indices]

        TC[t, :, :] = data_t
        #Control[t, :] = np.mean(data_t, axis=0)

        # 检测一个“分叉指标”：x1和x2差异符号变化（类比零交叉）
        D = X[:, 1] - X[:, 0]  # 节点1和节点2的x差异
        for k2 in range(1, len(D)):
            k1 = k2 - 1
            if D[k1] * D[k2] <= 0:
                y_cross = (X[k2, 0] * X[k1, 1] - X[k1, 0] * X[k2, 1]) / (D[k2] - D[k1])
                Z.append(b + abs(y_cross) * 1j)
    all_data = TC.reshape(TC.shape[0]*TC.shape[1], 3)
    # 截取初始阶段
    Control = TC[0, :, :]# Control[:stage0, :]

    return TC, Control, all_data, Z

class data_Lorenz():
    def __init__(self, args):
        self.noise_sigma = args.noise_sigma
        self.args = args
        self.N = args.trac 
        self.n = args.N #network size
        self.T = args.stage #total iteration steps
        self.V = args.V #dimension
        self.dt = args.dt
        self.ddt = args.ddt
        
        self.c = args.couple_str
        self.h = 2*(np.random.rand(self.n)-0.5)*0.5
        
        self.net = self.gen_net()
    
    def gene(self):
        Xss = self.gen_data() 
        #self.sav_data(Xss)
    
    def gen_net(self):
        args = self.args
        if args.direc:
            net = nx.DiGraph() 
        else:
            net = nx.Graph() 
        net.add_nodes_from(np.arange(self.n)) 
        if self.args.net_nam == 'case1':
            edges = np.array([[1,0]])#[1,0] is edge from 0(A) to 1(B). direct causality
            weights = np.array([self.args.beta])
            for i in range(edges.shape[0]): 
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam)
        elif self.args.net_nam == 'case2':
            edges = np.array([[1,0]])#non causality
            weights = np.array([0])
            for i in range(edges.shape[0]):
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam) 
        elif self.args.net_nam == 'case3':
            edges = np.array([[0,2],[1,2]]) #confounder
            weights = np.array([self.args.beta,self.args.beta])
            for i in range(edges.shape[0]):
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam)
        elif self.args.net_nam == 'case4':
            edges = np.array([[2,0],[1,2]]) # indirect causality
            weights = np.array([self.args.beta,self.args.beta])
            for i in range(edges.shape[0]):
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam)
        elif self.args.net_nam == 'case5':
            edges = np.array([[0,1]]) # inverse causality
            weights = np.array([self.args.beta])
            for i in range(edges.shape[0]):
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam)
        elif self.args.net_nam == 'case6':
            edges = np.array([[2,0],[2,1]]) # inverse causality
            weights = np.array([self.args.beta,self.args.beta])
            for i in range(edges.shape[0]):
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam)
        elif args.net_nam == 'edges':
            edges = np.array([[0,1],[0,2],[0,3],[0,4],[1,0],[1,2],[1,3],[2,1],[2,4],[3,2]])#[0,1] is edge from 1(B) to 0(A).
            weights = np.array([0.4,0.3,0.2,0.1,0.2,0.3,0.5,0.3,0.7,1.0])
            for i in range(edges.shape[0]):
                net.add_edge(edges[i,0],edges[i,1],weight=weights[i])
            print(args.net_nam)        
        elif args.net_nam == 'er': 
            for u, v in nx.erdos_renyi_graph(self.n, 0.6).edges():
                net.add_edge(u,v,weight=random.uniform(0,1))
        elif args.net_nam == 'ba':
            for u, v in nx.barabasi_albert_graph(self.n, 4).edges():
                net.add_edge(u,v,weight=random.uniform(1,1)) 
        elif args.net_nam == 'rg':
            for u, v in nx.random_regular_graph(4,self.n).edges():
                net.add_edge(u,v,weight=random.uniform(1,1))
            
        for i in range(args.N):
            swei = 0
            for j in net.neighbors(i):
                swei = swei+net.get_edge_data(i,j)['weight'] 
            for j in net.neighbors(i):
                net.edges[i,j]['weight'] = net.edges[i,j]['weight']/swei
        return(net)
    
    # self-dynamics
    def F(self, x, k):
        f = np.zeros(x.shape)
        f[0] = -10*(x[0]-x[1])
        f[1] = 28*(1+self.h[k])*x[0] - x[1] - x[0]*x[2]
        f[2] = -8/3*x[2] + x[0]*x[1]
        return(f)
    
    # coupling-dynamics
    def G(self, x, y):
        g = np.zeros(x.shape)
        g[0] = -10*(y[1]-x[1])
        return(g)
    
    def gen_data(self):
        T, N, n, V, dt, ddt = self.T, self.N, self.n, self.V, self.dt, self.ddt
        net, F, G = self.net, self.F, self.G
        c = self.c
        Xs = np.zeros((T*N,n,V))
        for Ni in range(N):
            # initial condition 
            x = np.zeros((T,n,V))
            x_cur = np.ones((n,V)) + 5*1e-1*np.random.rand(n,V) 
            x[0,:,:] = x_cur
            deln = int(dt/ddt)
            # dynamical equation
            for it in range(T*deln-1):
                for i in range(n):
                    f = F(x_cur[i,:],i)
                    g = 0
                    for j in net.neighbors(i):
                        g += G(x_cur[i,:],x_cur[j,:])*net.get_edge_data(i,j)['weight']
                    dx = (f + c*g)*ddt
                    x_cur[i,:] = x_cur[i,:] + dx
                if (it+1)%deln == 0:
                    x[int((it+1)/deln),:,:] = x_cur
            Xs[Ni*T:(Ni+1)*T,:,:] = x 
        Xss = np.zeros((T*N*V,n))
        for Vi in range(V):
            Xss[Vi*T*N:(Vi+1)*T*N,:] = Xs[:,:,Vi]
        noise = self.noise_sigma * np.random.randn(Xss.shape[0],Xss.shape[1])
        Xss += noise
        return Xss

##3 Rossler -sol-single
# 系统方程
def rossler_system(t, L, a, b, c):
    #a=0.2,b=0.2,c=5.7
    x, y, z = L
    dx = -y - z
    dy = x + a * y
    dz = b + z * (x - c)
    return [dx, dy, dz]

# 生成单个 Rossler 数据集
def  generate_rossler_dataset(
    N: int = 3,
    sample_num: int = 40,
    stage: int = 40,
    stage0: int = 40,
    a: float = 0.2,
    b: float = 0.2,
    t_short: float = 96.6,
    t_long: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[complex]]:

    # 初始化
    c_values = np.linspace(1, 6, stage)
    Control = np.zeros((stage, N))
    TC = np.zeros((stage, sample_num, N))
    Z = []
    t_eval = np.linspace(0, t_short, sample_num)
    t_eval1 = np.linspace(0, t_long, sample_num)
    for t, c in enumerate(c_values):
        # ---- 第一阶段：短时间积分 ----
        
        sol1 = solve_ivp(
            rossler_system,
            [0, t_short],
            [1, 1, 1],
            args=(a, b, c),
            dense_output=False,
            t_eval=t_eval
        )
        L1 = sol1.y.T  # shape (M1, 3)
        Control[t, :] = np.mean(L1[:, :3], axis=0)
        # ---- 第二阶段：长时间积分 ----
        sol2 = solve_ivp(
            rossler_system,
            [0, t_long],
           L1[-1],
            args=(a, b, c),
            dense_output=False#,
            #t_eval=t_eval1
        )
        L2 = sol2.y.T  # shape (M2, 3)
        # ---- 存储 ----
        TC[t, :, :] = L1[:sample_num, :3]
        # ---- 检测分叉 ----
        D = L2[:, 1] - L2[:, 0]  # y - x
        for k2 in range(1, len(D)):
            k1 = k2 - 1
            if D[k1] * D[k2] <= 0:
                y_cross = (L2[k2, 0] * L2[k1, 1] - L2[k1, 0] * L2[k2, 1]) / (D[k2] - D[k1]) - 0.2
                Z.append(c + y_cross * 1j)
                #break
    all_data = TC.reshape(TC.shape[0] * TC.shape[1], 3)
    # ---- 截取控制阶段 ----
    #Control = TC[0,:stage0, :]
    Control = Control[:stage0, :]
    return TC, Control, all_data, Z

##3.1 Rossler -3 variable
# 耦合 Rossler系统
def coupled_Rossler(x, t, sets, dx):
    #n_x, h, beta, A, sigma, a,b,c = sets
    n_x, dt, sample_num, h, beta, A, sigma,a,b,c= sets
    r = np.zeros(x.shape)
    noise = np.random.normal(loc=0, scale=sigma, size=3 * n_x)
    for k in range(n_x):
        #xk, yk, zk = x[3*k:3*k+3]
        #coupling = c * np.dot(A[k], x[::3] - xk)
        if k == 0:
            r[k*3+0]= -x[k*3+0]-x[k*3+1] +beta*A[k]@(x[1::3]-x[k*3+1]) + noise[0+k*3]+dx
        else:
            r[k*3+0]= -x[k*3+0]-x[k*3+1] +beta*A[k]@(x[1::3]-x[k*3+1]) + noise[0+k*3]
        r[k*3+1]= (1+h[k])*x[k*3+0] + a*x[k*3+1] + noise[1+k*3]
        r[k*3+2]= b + x[k*3+2] *(x[k*3+0]-c) + noise[3*k + 2]
    return r

#生成耦合 Rossler 数据集
def gen_data_norm_Rossler(n_x, A, n_data, stage0, dx=0.001, beta = 0.3, sigma_dyn = 0, sigma_obs = 0, dt = 0.01):
    h  = 2*(np.random.rand(n_x)-0.5)*0.06
    a=0.2
    b=0.2
    c=5.7
    setting = (n_x, dt, n_data, h, beta, A, sigma_dyn,a,b,c)
    u0 = np.array([7, 9, 28])
    x0 = u0 + np.random.random((n_x,3))*0.3

#     X = gen_data(setting, x0)
    X = RK4(coupled_Rossler, x0.flatten(), setting, dx)
    X1 = RK4(coupled_Rossler, x0.flatten(), setting, dx)
    
    #q1 = np.percentile(X, 25, interpolation='midpoint', axis=0)
    #q2 = np.percentile(X, 50, interpolation='midpoint', axis=0)
    #q3 = np.percentile(X, 75, interpolation='midpoint', axis=0)

    #X = (X - q2)/(q3 - q1)
    
    #if sigma_obs != 0:
    #    noise_obs = np.random.normal(loc=0, scale=sigma_obs, size=X.shape)
    #    X += noise_obs
    indices = np.arange(0, n_x * 3, 3)  # 生成索引 [0, 3, 6, ...] 直到 (n-1)*3
    data = X[:, indices]
    #data=X[:,[0,3,6]]
    #data = np.column_stack((
    #X[:, 0:3].reshape(-1),   # 第 1-3 列
    #X[:, 3:6].reshape(-1),   # 第 4-6 列
    #X[:, 6:9].reshape(-1) ))   # 第 7-9 列
    TC=data.reshape(data.shape[0], 1, data.shape[1])
    Control= X1[:, indices][:stage0,:]
    return TC, Control,data

def generate_coupled_rossler_dataset(
    N: int,
    A: np.ndarray,
    sample_num: int = 40,
    stage: int = 40,
    stage0: int = 40,
    beta: float = 0.3,
    sigma_dyn: float = 0.01,
    dt: float = 0.01,
    dx: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, List[complex]]:

    c_values = np.linspace(1, 6, stage)
    Control = np.zeros((sample_num, N))
    TC = np.zeros((stage, sample_num, N))
    TC1 = np.zeros((stage, sample_num, N))
    Z = []

    for t, c in enumerate(c_values):
        h = 2 * (np.random.rand(N) - 0.5) * 0.06
        a=0.2
        b=0.2
        setting = (N, dt, sample_num, h, beta, A, sigma_dyn,a,b,c)

        # 初始状态
        u0 = np.array([1.0, 1.0, 1.0])
        x0 = u0 + np.random.random((N, 3)) * 0.3

        # 演化
        X = RK4(coupled_Rossler, x0.flatten(), setting, dx)
        X1 = RK4(coupled_Rossler, x0.flatten(), setting, dx)

        # 提取每个节点的 x 分量
        indices = np.arange(0, N * 3, 3)
        data_t = X[:, indices]
        data_t1 = X1[:, indices]

        TC[t, :, :] = data_t
        TC1[t, :, :] = data_t1
        #Control[t, :] = np.mean(data_t, axis=0)

        # 分叉检测：节点1和2的x差异符号变化
        D = X[:, 7] - X[:, 6]
        for k2 in range(1, len(D)):
            k1 = k2 - 1
            if D[k1] * D[k2] <= 0:
                y_cross = (X[k2, 6] * X[k1, 7] - X[k1, 6] * X[k2, 7]) / (D[k2] - D[k1]) - 0.2
                Z.append(c + y_cross * 1j)
    all_data = TC.reshape(TC.shape[0]*TC.shape[1], 3)
    Control = TC1[0, :, :]
    return TC, Control, all_data, Z

##4 Simulate GRN network
def simulate_gene_network(args,stage0, sample_num=10, delta_t=1, L=3100, sigma=0.1, seed=42):
    """
    模拟 8 节点基因调控网络的动态演化过程（包含分岔控制）
    
    参数:
        sample_num : int
            每个时间点的样本数
        delta_t : float
            时间步长
        L : int
            时间长度
        sigma : float
            噪声幅度
        seed : int
            随机种子，保证可复现性

    返回:
        Control : ndarray, shape = (sample_num, 8)
            控制组样本（稳定阶段）
        TC : ndarray, shape = (29, sample_num, 8)
            随分岔参数变化的系统状态（时间序列）
    """
    np.random.seed(seed)
    e = np.e
    N = 8
    NN = int(round(L / delta_t))
    ts = np.zeros(NN)
    
    # ---------- 初始化 X ----------
    X = np.random.uniform(1, 5, size=(N, 1))

    # ---------- 定义分岔参数 p ----------
    p = np.zeros(29)
    for t in range(20):
        p[t] = -(0.5 - t * 0.025)
    p[20] = -0.005
    for t in range(21, 29):
        p[t] = 0 + (t - 20) * 0.025
    beta=args.beta
    # ---------- 定义网络拓扑 D ----------
    D = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [beta, beta, 1, 0, 0, 0, 0, 0],
        [0, beta, 0, 1, 0, 0, 0, 0],
        [0, 0, beta, 0, 1, 0, 0, 0],
        [0, 0, beta, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, beta, 1, 0],
        [0, 0, 0, 0, 0, beta, 0, 1]
    ])

    # ---------- Control 样本 ----------
    pp = np.linspace(-0.50, -0.45, stage0)
    X = np.zeros((N, NN))
    CC1 = np.zeros((N, stage0))
    for t in range(stage0):
        qq = 0.96 ** (1 / abs(pp[t]))
        E = np.diag([-3.9*qq, -3.5, -3.62, -3.75, -3.65, -3.72, -3.57, -3.68])
        #E = np.diag([-0.39*qq, -0.35, -0.362, -0.375, -0.365, -0.372, -0.357, -0.368])
        J = D @ E @ np.linalg.inv(D)
        for i in range(NN - 1):
            eJ = expm(J * delta_t)
            noise = sigma * np.random.randn(N) * delta_t + 1e-7
            X[:, i+1] = eJ @ X[:, i] + noise
        CC1[:, t] = X[:, 2999]
    #Control = CC1[:, -1]  # 取最后阶段作为控制状态
    Control = CC1.reshape(stage0, N) # shape = (sample_num, N)

    # ---------- TC 样本 ----------
    TC = np.zeros((29, sample_num, N))
    for t in range(29):
        q = 0.96 ** (1 / abs(p[t]))
        E = np.diag([-3.9*q, -3.5, -3.62, -3.75, -3.65, -3.72, -3.57, -3.68])
        #E = np.diag([-0.39*q, -0.35, -0.362, -0.375, -0.365, -0.372, -0.357, -0.368])
        J = D @ E @ np.linalg.inv(D)
        for k in range(sample_num):
            X = np.zeros((N, NN))
            X[:, 0] = np.random.randn(N) * 1e-6
            for i in range(NN - 1):
                eJ = expm(J * delta_t)
                noise = sigma * np.random.randn(N) * delta_t + 1e-7
                X[:, i+1] = eJ @ X[:, i] + noise
            TC[t, k, :] = X[:,2999]
    all_data = TC.reshape(TC.shape[0]*TC.shape[1], N)
    return TC, Control, all_data, p


def _regress_resid(X, Z):
    """回归残差：去除 Z 的线性影响"""
    if Z.size == 0:
        return X
    Z_ = np.column_stack((np.ones(Z.shape[0]), Z))
    B = pinv(Z_.T @ Z_) @ Z_.T @ X
    resid = X - Z_ @ B
    return resid


def _partialcorr_two(x, y, Z):
    """计算两个变量在 Z 控制下的偏相关"""
    rx = _regress_resid(x.reshape(-1, 1), Z).ravel()
    ry = _regress_resid(y.reshape(-1, 1), Z).ravel()
    return np.corrcoef(rx, ry)[0, 1]


def _partial_pval(R, n, k):
    """根据偏相关计算近似 p 值（双尾）"""
    df = np.maximum(n - k - 2, 1)
    t_stat = R * np.sqrt(df / np.maximum(1 - R ** 2, 1e-12))
    pval = 2 * (1 - t.cdf(np.abs(t_stat), df))
    return pval


def partialcorr(X, Y=None, Z=None):
    """
    计算线性偏相关系数矩阵（类似 MATLAB partialcorr）
    
    参数
    ----
    X : ndarray (n × p1)
        变量矩阵，行是样本，列是变量。
    Y : ndarray (n × p2), optional
        第二组变量（若给出，则计算 X 与 Y 间的偏相关）。
    Z : ndarray (n × q), optional
        控制变量矩阵。
        
    返回
    ----
    coef : ndarray
        偏相关系数矩阵。
    pval : ndarray
        对应的 p 值矩阵。
    """
    # 确保二维
    X = np.atleast_2d(np.asarray(X))
    if Y is not None:
        Y = np.atleast_2d(np.asarray(Y))
    if Z is not None:
        Z = np.atleast_2d(np.asarray(Z))
    
    n = X.shape[0]

    # ============ Case 1: partialcorr(X) ============
    if Y is None and Z is None:
        p = X.shape[1]
        coef = np.zeros((p, p))
        for i in range(p):
            for j in range(i, p):
                idx = [k for k in range(p) if k not in (i, j)]
                if len(idx) == 0:
                    # 普通皮尔逊相关
                    r = np.corrcoef(X[:, i], X[:, j])[0, 1]
                else:
                    r = _partialcorr_two(X[:, i], X[:, j], X[:, idx])
                coef[i, j] = coef[j, i] = r
        pval = _partial_pval(coef, n, X.shape[1]-2)
        return coef, pval

    # ============ Case 2: partialcorr(X, Z) ============
    elif Y is None and Z is not None:
        resid_X = _regress_resid(X, Z)
        coef = np.corrcoef(resid_X, rowvar=False)
        pval = _partial_pval(coef, n, Z.shape[1])
        return coef, pval

    # ============ Case 3: partialcorr(X, Y, Z) ============
    elif Y is not None and Z is not None:
        resid_X = _regress_resid(X, Z)
        resid_Y = _regress_resid(Y, Z)
        coef = np.corrcoef(resid_X.T, resid_Y.T)[:X.shape[1], X.shape[1]:]
        pval = _partial_pval(coef, n, Z.shape[1])
        return coef, pval

    # ============ Case 4: partialcorr(X, Y) ============
    elif Y is not None and Z is None:
        coef = np.corrcoef(X.T, Y.T)[:X.shape[1], X.shape[1]:]
        pval = _partial_pval(coef, n, 0)
        return coef, pval

    else:
        raise ValueError("Invalid input combination for partialcorr.")
    
def load_geo_dataset(DATASETS, name: str, to_anndata: bool = True) -> AnnData:
    """
    自动下载并加载 GEO 单细胞数据集，返回 AnnData 对象。
    
    参数
    ----
    name : str
        GEO 数据集编号（如 "GSE75748"）
    to_anndata : bool
        是否返回 AnnData 对象（True）或原始 GEO 对象（False）
        
    返回
    ----
    AnnData 对象 (scanpy 兼容)
    """
    name = name.upper().strip()
    if name not in DATASETS:
        raise ValueError(f"未知数据集: {name}. 可选: {list(DATASETS.keys())}")

    cache_path = os.path.join(CACHE_DIR, f"{name}.h5ad")

    # 若已缓存，直接加载
    if os.path.exists(cache_path):
        print(f"✅ 已找到缓存数据集: {cache_path}")
        return sc.read_h5ad(cache_path)

    print(f"📥 正在从 GEO 下载 {name} ...")
    gse = GEOparse.get_GEO(geo=name, destdir=CACHE_DIR, how="full")

    # 自动解析表达矩阵
    gsm_list = list(gse.gsms.values())
    print(f"🔍 包含 {len(gsm_list)} 个样本（GSM 条目）")

    # 尝试构建表达矩阵
    expr_dfs = []
    meta = []

    for gsm in tqdm(gsm_list, desc=f"Parsing GSM entries for {name}"):
        if hasattr(gsm, "table") and gsm.table is not None:
            df = gsm.table
            if "ID_REF" in df.columns and "VALUE" in df.columns:
                df = df[["ID_REF", "VALUE"]].set_index("ID_REF")
                df.columns = [gsm.name]
                expr_dfs.append(df)
        # 收集元数据
        meta.append(gsm.metadata)

    if len(expr_dfs) == 0:
        raise RuntimeError(f"❌ 未能解析 {name} 的表达矩阵，请手动检查 GEO 文件格式。")

    # 拼接矩阵
    expr = pd.concat(expr_dfs, axis=1)
    expr = expr.apply(pd.to_numeric, errors="coerce").fillna(0)

    # 构造 obs
    obs = pd.DataFrame({"sample": expr.columns})
    obs.index = expr.columns

    # 构造 var
    var = pd.DataFrame(index=expr.index)

    # 转换为 AnnData
    adata = AnnData(X=expr.T, obs=obs, var=var)
    adata.uns["geo_accession"] = name
    adata.uns["description"] = DATASETS[name]["desc"]

    # 保存缓存
    adata.write_h5ad(cache_path)
    print(f"💾 数据已缓存到 {cache_path}")

    return adata

def smooth(y, span=5, method='moving', degree=2):
    """
    平滑函数（简化版）
    
    参数：
        y : array-like, 输入数据
        span : int, 平滑窗口长度（奇数）
        method : str, 平滑方法 ['moving', 'lowess', 'sgolay']
        degree : int, Savitzky-Golay 平滑的多项式阶数（默认 2）
    
    返回：
        np.ndarray, 平滑后的数据
    """
    y = np.asarray(y).flatten()
    n = len(y)
    if n == 0:
        return y
    if span > n:
        span = n
    if span % 2 == 0:  # 确保窗口为奇数
        span -= 1

    if method == 'moving':
        kernel = np.ones(span) / span
        y_smooth = np.convolve(y, kernel, mode='same')

    elif method == 'lowess':
        frac = span / n if span < n else 1.0
        y_smooth = lowess(y, np.arange(n), frac=frac, return_sorted=False)

    elif method == 'sgolay':
        if degree >= span:
            degree = span - 1
        y_smooth = savgol_filter(y, span, degree)

    else:
        raise ValueError(f"未知的平滑方法: {method}")

    return y_smooth

def analyze_sergio_expression(expr_clean_dif, num_states=7):
    """
    分析 SERGIO 模拟或真实单细胞表达矩阵：
    - PCA / tSNE 可视化
    - 每状态表达分布统计
    - 伪时间轨迹绘制（基于 PCA 第一主轴）
    
    参数:
        expr_clean_dif: np.ndarray 或 pd.DataFrame
            shape = (num_genes, num_cells)
        num_states: int
            模拟的状态数（默认7）
    """
    # --- Step 0: 转置为 cells × genes
    if isinstance(expr_clean_dif, pd.DataFrame):
        data = expr_clean_dif.values.T
        gene_names = expr_clean_dif.index
    else:
        data = expr_clean_dif.T
        gene_names = np.arange(expr_clean_dif.shape[0])
    
    num_cells, num_genes = data.shape
    print(f"✅ 数据维度: {num_cells} cells × {num_genes} genes")
    
    # --- Step 1: 标准化
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    # --- Step 2: PCA
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(data_scaled)
    print(f"✅ PCA 解释方差比: {pca.explained_variance_ratio_[:3]}")
    
    # --- Step 3: t-SNE
    tsne_result = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(data_scaled)
    
    # --- Step 4: 状态划分（简单划分或聚类可替代）
    state_ids = np.repeat(np.arange(num_states), num_cells // num_states + 1)[:num_cells]
    return  pca_result, tsne_result, state_ids, data,gene_names

    # --- Step 5: 绘制 PCA / t-SNE

def visualize_sergio_trajectory(sim, expr_clean_dif, bMat, num_states=7):
    """
    可视化 SERGIO 模拟的真实分化轨迹：
    1. 分叉结构图（top-down 布局）
    2. PCA 图 + 群体中心箭头
    3. t-SNE 散点图
    """
    # Step 1. 获取细胞标签
    num_cells_total = expr_clean_dif.shape[1]
    cells_per_state = num_cells_total // num_states
    cell_labels = np.repeat(np.arange(1, num_states + 1), cells_per_state)
    if len(cell_labels) < num_cells_total:
        cell_labels = np.append(cell_labels, [num_states] * (num_cells_total - len(cell_labels)))
    print(f"✅ 每状态细胞数: {cells_per_state}, 总细胞数: {num_cells_total}")
    
    # Step 2. 分叉结构图（Top-down layout）
    G = nx.DiGraph()
    for i in range(num_states):
        for j in range(num_states):
            if bMat[i, j] > 0:
                G.add_edge(f"State {i+1}", f"State {j+1}", weight=bMat[i, j])

    # 计算层次
    levels = {}
    def dfs(node, level):
        if node in levels:
            return
        levels[node] = level
        for succ in G.successors(node):
            dfs(succ, level+1)
    dfs("State 1", 0)
    
    max_level = max(levels.values())
    level_nodes = [[] for _ in range(max_level+1)]
    for node, level in levels.items():
        level_nodes[level].append(node)
    
    pos = {}
    for level, nodes in enumerate(level_nodes):
        n_nodes = len(nodes)
        for i, node in enumerate(nodes):
            x = i - (n_nodes-1)/2  # 居中排列
            y = -level  # 上到下
            pos[node] = (x, y)

    plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_color="green", node_size=1000,
            arrows=True, arrowstyle='-|>', arrowsize=20, width=2)
    plt.title("Differentiation Graph (Top-down Layout)")
    plt.show()
    
    # Step 3. PCA 可视化 + 群体中心箭头
    data = expr_clean_dif.T
    data_scaled = StandardScaler().fit_transform(data)
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data_scaled)
    
    cmap = cm.get_cmap('tab10', num_states)
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        pca_result[:, 0], pca_result[:, 1],
        c=cell_labels, cmap=cmap, s=12, alpha=0.7
    )
    cbar = plt.colorbar(scatter, ticks=np.arange(1, num_states+1))
    cbar.ax.set_yticklabels([f'Celltype {i}' for i in range(1, num_states+1)])
    cbar.set_label('Cell type', fontsize=12)
    plt.xlabel('PC1', fontsize=12)
    plt.ylabel('PC2', fontsize=12)
    plt.title('PCA with differentiation trajectory', fontsize=14, weight='bold')
    
    # Step 4. 计算每个状态中心并绘制箭头
    centers = []
    for s in range(1, num_states+1):
        idx = np.where(cell_labels == s)[0]
        centers.append(pca_result[idx].mean(axis=0))
    centers = np.array(centers)
    
    for i in range(num_states):
        for j in range(num_states):
            if bMat[i, j] > 0:
                x_start, y_start = centers[i]
                x_end, y_end = centers[j]
                plt.arrow(x_start, y_start,
                          (x_end - x_start) * 0.95, (y_end - y_start) * 0.95,
                          color='black', alpha=0.9,
                          head_width=0.5, head_length=0.6,
                          length_includes_head=True, linewidth=3)
    
    for k, (x, y) in enumerate(centers):
        plt.scatter(x, y, color=cmap(k), s=120, edgecolor='k', zorder=5)
        plt.text(x + 0.4, y + 0.4, f"Celltype {k+1}", fontsize=14, weight='bold', color=cmap(k))
    
    plt.tight_layout()
    plt.show()
    
    # Step 5. t-SNE 散点图
    tsne_result = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(data_scaled)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(tsne_result[:, 0], tsne_result[:, 1],
                          c=cell_labels, cmap=cmap, s=10)
    cbar = plt.colorbar(scatter, ticks=np.arange(1, num_states+1))
    cbar.ax.set_yticklabels([f'Celltype {i}' for i in range(1, num_states+1)])
    cbar.set_label('Cell type', fontsize=12)
    plt.xlabel('tSNE1', fontsize=12)
    plt.ylabel('tSNE2', fontsize=12)
    plt.title('t-SNE colored by true differentiation state', fontsize=14)
    plt.show()
    
    return {
        "cell_labels": cell_labels,
        "pca": pca_result,
        "tsne": tsne_result,
        "centers": centers
    }

def CausalNet_judge(causal_index): 
    N=causal_index.shape[0]
    Net_causal=np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:         
                if causal_index[i,j]<=0.5:
                    Net_causal[i,j]=0
                elif causal_index[i,j]>0.5:
                    Net_causal[i,j]=1
    return Net_causal

class MinMaxNormalize:
    """
    Minmax normalization for a torch tensor to (-1, 1)

    Parameters
    ----------
    tensor: torch.Tensor
        The tensor to be normalized
    dim: int
        The dimension to be normalized
    """

    def __init__(self, x, dim=0, dtype="float64"):
        self.dim = dim
        self.dtype = dtype
        x = x.astype(self.dtype)
        self.min = np.min(x, axis=dim, keepdims=True)
        self.max = np.max(x, axis=dim, keepdims=True)

    def normalize(self, x):
        x = x.astype(self.dtype)
        return 2 * (x - self.min) / (self.max - self.min) - 1

    def denormalize(self, x):
        x = x.astype(self.dtype)
        return (x + 1) / 2 * (self.max - self.min) + self.min

class MinMaxNormalize01:
    """
    Minmax normalization for a torch tensor to (0, 1)

    Parameters
    ----------
    tensor: torch.Tensor or np.ndarray
        The tensor to be normalized
    dim: int
        The dimension to be normalized
    """

    def __init__(self, x, dim=0, dtype="float64"):
        self.dim = dim
        self.dtype = dtype
        x = x.astype(self.dtype)
        self.min = np.min(x, axis=dim, keepdims=True)
        self.max = np.max(x, axis=dim, keepdims=True)

    def normalize(self, x):
        x = x.astype(self.dtype)
        return (x - self.min) / (self.max - self.min)

    def denormalize(self, x):
        x = x.astype(self.dtype)
        return x * (self.max - self.min) + self.min