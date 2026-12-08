import numpy as np
from typing import Callable, Tuple, Dict
from scipy.stats import ttest_ind
from sklearn.preprocessing import minmax_scale
from numba import njit, prange
from SCM import scm
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from utils import MinMaxNormalize01

# ==========================================================
# 模块 1: 计算基础因果网络 (case/control 比较)
# ==========================================================

def compute_p_edge(
    args,
    PSCM_func: Callable,
    E: int,
    tau: int,
    maxL: int,
    maxL0: int,
    N: int,
    Condi_NN: int,
    stage: int,
    Control: np.ndarray,
    TC: np.ndarray,
    #all_data: np.ndarray,
) -> np.ndarray:
    """
    Compute p_edge[t,i,j] by calling PSCM_func for control and for each case.
    PSCM_func should accept (E, maxL, tau, N, data) and return shape (N,N,L')
    """
    #causal_net0,_ = PSCM_func(E, maxL0, tau, N, Control, Condi_NN)
    #causal_net_global,_ = PSCM_func(E, all_data.shape[0], tau, N, all_data.squeeze(1), Condi_NN)
    causal_net0,_ = PSCM_func(args, maxL0,  Control)
    #causal_net0 = np.loadtxt('/home/disk1/yanjinling/YJL_run/Python/Code_DCE2025/causal_net_control.csv', delimiter=',')

    #causal_net_global = PSCM_func(args, all_data.shape[0],  all_data.squeeze(1))
    print("Causal network0 over")
    p_edge = np.zeros((stage, N, N), dtype=float)

    for t in range(stage):
        TC_case = TC[t, :, :]            # shape (N, sample_num)
        case_data = np.vstack([Control, TC_case])  # (maxL, N)
        #causal_net,_ = PSCM_func(E, maxL, tau, N, case_data)
        causal_net,_ = PSCM_func(args, maxL, case_data)
        p_edge[t,] = np.abs(causal_net - causal_net0)
        print("t=",t)
        print("p_edge for t over")
    return p_edge#, causal_net_global


# ==========================================================
# 模块 2: 阈值稀疏化 + 邻接索引计算
# ==========================================================
def compute_neighbors(p_edge: np.ndarray):
    """
    参数:
        p_edge : np.ndarray
            形状 (stage, N, N)，每一层为一个时间阶段的网络矩阵。

    返回:
        dict:
            {
                "N_i_out": np.ndarray (stage, N),
                "N_i_in": np.ndarray (stage, N),
                "Neigh_idx_out": np.ndarray (stage, N, N),
                "Neigh_idx_in": np.ndarray (stage, N, N)
            }
    """
    stage, N, _ = p_edge.shape
    # 初始化
    N_i_out = np.zeros((stage, N), dtype=int)
    N_i_in = np.zeros((stage, N), dtype=int)
    Neigh_idx_out = np.zeros((stage, N, N), dtype=int)
    Neigh_idx_in = np.zeros((stage, N, N), dtype=int)

    for t in range(stage):
        for i in range(N):
            # === 出邻居 ===
            row = p_edge[t, i, :]                 # i -> j
            N_i_out[t, i] = np.count_nonzero(row) # 出度统计
            idx1 = np.argsort(-row)               # 降序索引
            Neigh_idx_out[t, i, :] = idx1

            # === 入邻居 ===
            col = p_edge[t, :, i]                 # j -> i
            N_i_in[t, i] = np.count_nonzero(col)  # 入度统计
            idx2 = np.argsort(-col)
            Neigh_idx_in[t, :, i] = idx2

    return {
        "N_i_out": N_i_out,
        "N_i_in": N_i_in,
        "Neigh_idx_out": Neigh_idx_out,
        "Neigh_idx_in": Neigh_idx_in,
    }

# ==========================================================
# 模块 3: 计算 Boolean 状态 (显著性差异)
# ==========================================================

def compute_boolean_state(
    Control: np.ndarray,
    TC: np.ndarray,
    N_i_in: np.ndarray,
    Neigh_idx_in: np.ndarray,
    N_i_out: np.ndarray,
    Neigh_idx_out: np.ndarray,
    alpha: float = 0.1,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute boolean state probabilities (state_sigma) for network nodes.

    Parameters
    ----------
    Control : np.ndarray
        Control data of shape (samples, N)
    TC : np.ndarray
        Time-course data of shape (stage, N, samples)
    N_i_in : np.ndarray
        Number of incoming neighbors, shape (stage, N)
    Neigh_idx_in : np.ndarray
        Indices of incoming neighbors, shape (stage, N, N)
    alpha : float, optional
        Significance threshold for t-test (default 0.05)
    eps : float, optional
        Small constant to avoid division by zero (default 1e-6)

    Returns
    -------
    state_sigma : np.ndarray
        Boolean state probability matrix of shape (stage, N)
    """
    stage = TC.shape[0]
    N = Control.shape[1]
    sample_num = TC.shape[1]

    # 初始化
    d = np.zeros((stage, N))
    state_sigma = np.zeros((stage, N))
    state_sigma_in = np.zeros((stage, N))
    state_sigma_out = np.zeros((stage, N))

    # === 第一部分：显著性检验 ===
    for t in range(stage):
        for i in range(N):
            A = Control[:, i]
            B = TC[t, :, i].reshape(1, sample_num).ravel()
            _, p_value = ttest_ind(A, B, equal_var=False)
            # H=0 表示接受原假设 => d=0; 否则 d=1
            d[t, i] = 0.0 if p_value > alpha else 1.0

    # === 第二部分：计算节点布尔状态 ===
    for t in range(stage):
        for i in range(N):
            nin = int(np.squeeze(N_i_in[t, i])) if np.ndim(N_i_in[t, i]) > 0 else int(N_i_in[t, i])
            if nin > 0:
                for j in range(nin):
                    neigh_in = int(Neigh_idx_in[t, j, i])
                    state_sigma_in[t, i] += d[t, neigh_in]
                state_sigma_in[t, i] /= (nin + eps)
            else:
                state_sigma_in[t, i] = 0.0
            nout = int(np.squeeze(N_i_out[t, i])) if np.ndim(N_i_out[t, i]) > 0 else int(N_i_out[t, i])
            if nout > 0:
                for k in range(nout):
                    neigh_out = int(Neigh_idx_out[t, i, k])
                    state_sigma_out[t, i] += d[t, neigh_out]
                state_sigma_out[t, i] /= (nout + eps)
            else:
                state_sigma_out[t, i] = 0.0
            state_sigma[t,i]=state_sigma_in[t, i]+state_sigma_out[t, i]

    return state_sigma

# ==========================================================
# 模块 4: 计算平均场能量与有效信息 (Mean-field + EI)
# ==========================================================

#@njit(parallel=True, fastmath=True)
def compute_effective_information(
    TC: np.ndarray,
    p_net_edge: np.ndarray,
    N_i_in: np.ndarray,
    N_i_out: np.ndarray,
    Neigh_idx_in: np.ndarray,
    Neigh_idx_out: np.ndarray,
    state_sigma: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    """
    Numba-accelerated computation of E_Field, H_in, H_out, EI series.
    Inputs are numpy arrays with appropriate dtypes (float64 / int64).
    """
    e = 1e-6
    stage = TC.shape[0]
    N = TC.shape[2]


    E_Field = np.zeros((stage, N), dtype=np.float64)
    # compute E_Field
    for t in prange(stage):
        for i in range(N):
            E1 = state_sigma[t, i] * np.mean(TC[t, :,i])
            E2 = 0.0
            nin = int(N_i_in[t, i])
            if nin > 0:
                for idx in range(nin):
                    j = int(Neigh_idx_in[t, idx, i])
                    E2 += p_net_edge[t, j, i] * np.mean(TC[t, :,j])
                E_Field[t, i] = E1 + E2 / (nin + e)
            else:
                E_Field[t, i] = E1

    # normalize E_Field per column (feature) across t -> emulate minmax_scale with axis=0
    # compute min & max per column
    scaler = MinMaxScaler(feature_range=(0, 1))
    E_Field_norm = scaler.fit_transform(E_Field)
    E_Field = E_Field_norm 

    H_in = np.zeros(stage, dtype=np.float64)
    H_out = np.zeros(stage, dtype=np.float64)
    h_out_a_t =np.zeros((stage, N), dtype=np.float64)
    h_in_a_t = np.zeros((stage, N), dtype=np.float64)
    h_a_t = np.zeros((stage, N), dtype=np.float64)

    #H_in_a = np.zeros(stage, dtype=np.float64)
    #H_out_a = np.zeros(stage, dtype=np.float64)
    EI = np.zeros(stage, dtype=np.float64)
    EI1 = np.zeros(stage, dtype=np.float64)
    #EI_a = np.zeros(stage, dtype=np.float64)
    #delta_EI = np.zeros(stage, dtype=np.float64)
    # compute H_in, H_out, etc.
    for t in range(stage):
        for i in range(N):
            # ---- out neighbors ----
            h_out_a = 0.0
            h_in_a = 0.0
            nout = int(np.squeeze(N_i_out[t, i]))
            for jj in range(nout):
                j_idx = int(Neigh_idx_out[t, i, jj])
                p_out_jj=p_net_edge[t, i, j_idx]#/sum(p_net_edge[t, i, Neigh_idx_out[t, i, :nout]])
                #a=np.array([np.mean(TC[t, :, i]), np.mean(TC[t, :, i])])
                #a=MinMaxNormalize01(a).normalize(a)

                # term_a: use mean over samples of TC[t,i,:] to be consistent with H_in_a
                term_a = abs(p_out_jj * np.mean(TC[t, :, i]))#/(np.mean(TC[t, :, i])*nout))
                #if term_a != 0.0:
                h_out_a += term_a * np.log(term_a + e)
            h_out_a_t[t,i]=-h_out_a/nout

            # ---- in neighbors: accumulate H_in1 for node i ----
            #hin_sum = 0.0
            term_b = 0.0
            nin = int(np.squeeze(N_i_in[t, i]))
            for kk in range(nin):
                k_idx = int(Neigh_idx_in[t, kk, i])
                p_in_kk=p_net_edge[t, k_idx, i]#/sum(p_net_edge[t, Neigh_idx_in[t, :nin, i], i])
                #b=np.mean(TC[t, :,  Neigh_idx_in[t, :nin, i]],axis=1)
                #b=MinMaxNormalize01(b).normalize(b)
                TC_kk=np.mean(TC[t, :, k_idx])#/np.sum(np.mean(TC[t, :,  Neigh_idx_in[t, :nin, i]],axis=1))
                term_b= abs(p_in_kk * TC_kk)
                #if term_b != 0.0:
                h_in_a += term_b * np.log(term_b + e)
            h_in_a_t[t,i]=-h_in_a/nin
            h_a_t[t,i]=h_in_a_t[t,i]+h_out_a_t[t,i]

        # normalize / finalize for this t
        H_out[t] = np.mean(h_out_a_t[t,:])
        H_in[t] = np.mean(h_in_a_t[t,:])
        
        EI[t] = H_in[t] + H_out[t]

    return E_Field, H_out, H_in, EI, h_in_a_t, h_out_a_t, h_a_t, Neigh_idx_in, Neigh_idx_out

# ==========================================================
# 模块 5: 主函数
# ==========================================================
def causal_embedding_entropy(
    args,
    TC: np.ndarray,
    Control: np.ndarray,
    #all_data:np.ndarray,
    maxL: int,
    maxL0: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Optimized DCE pipeline:
      - compute_p_edge (calls PSCM_func per t)
      - threshold_and_neighbors_fast (np.argpartition)
      - compute_boolean_state (ttest)
      - compute_effective_information_numba (numba-parallel)
    """

    #normalizer0 = MinMaxNormalize01(Control)
    #Control = normalizer0.normalize(Control)
    #normalizer1 = MinMaxNormalize01(TC.reshape(TC.shape[0]*TC.shape[1],TC.shape[2]))
    #TC0 = normalizer1.normalize(TC.reshape(TC.shape[0]*TC.shape[1],TC.shape[2]))
    #TC=TC0.reshape(TC.shape[0],TC.shape[1],TC.shape[2])
    # Step 1
    print("Causal network inference begining!")
    p_edge= compute_p_edge(args, pscm, args.E, args.tau, maxL, maxL0, args.N, args.Condi_NN, args.stage, Control, TC)
    print("Causal network inference over!")

    # Step 2 (fast)
    print("compute_neighbors begining!")
    Net_dict=compute_neighbors(p_edge)
    print("compute_neighbors over!")

    # Step 3
    state_sigma = compute_boolean_state(Control, TC, Net_dict["N_i_in"], Net_dict["Neigh_idx_in"], Net_dict["N_i_out"], Net_dict["Neigh_idx_out"])

    # Step 4 (numba)
    # Ensure arrays have correct dtypes for numba
    E_Field, H_out, H_in, EI,EI1, h_in_a_t, h_out_a_t, h_a_t, Neigh_idx_in, Neigh_idx_out = compute_effective_information(
        TC.astype(np.float64),
        p_edge.astype(np.float64),
        Net_dict["N_i_in"].astype(np.int64),
        Net_dict["N_i_out"].astype(np.int64),
        Net_dict["Neigh_idx_in"].astype(np.int64),
        Net_dict["Neigh_idx_out"].astype(np.int64),
        state_sigma.astype(np.float64),
    )

    # compute p_edge returned, and the other results
    return p_edge,E_Field, H_out, H_in, EI, EI1,h_in_a_t, h_out_a_t, h_a_t, Neigh_idx_in, Neigh_idx_out

