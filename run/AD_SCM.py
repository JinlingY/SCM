import numpy as np
import pandas as pd
np.int = int
np.float = float
from sergio.sergio import sergio
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import networkx as nx
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore
import seaborn as sns
import os
import matplotlib.cm as cm
import time 
import argparse
from run.utils import generate_sergio_dynamics,parse_grn_file,analyze_sergio_expression, visualize_sergio_trajectory,smooth
from run.DCE import causal_embedding_entropy
from run.SCM import scm
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

parser = argparse.ArgumentParser('Delay causal entropy')
parser.add_argument('--N', type=float, default=473, help="number of variables.")
parser.add_argument('--E', type=float, default=3, help="dimension of delay embedding.")
parser.add_argument('--tau', type=float, default=1, help="time delay.")
parser.add_argument('--Condi_NN', type=float, default=3, help="number of neighbors.")
parser.add_argument('--sample_num', type=float, default=100, help="number of samples at each stage/ time point.")
parser.add_argument('--stage', type=float, default=4, help="number of stages of time series dataset.")
parser.add_argument('--stage0', type=float, default=20, help="number of samples of Control dataset.")
parser.add_argument('--maxfdelay', type=float, default=3, help="input length of window.")
parser.add_argument('--nn', type=float, default=4, help="input length of window.")
parser.add_argument('--beta', type=float, default=0.3, help="coupled strength.")
parser.add_argument('--dt', type=float, default=0.001, help="coupled strength.")
args = parser.parse_args()

start_time = time.perf_counter()
##setting path
target_dir = r"/.../SCM"
os.chdir(target_dir)


##import data
TC=np.loadtxt(f'/.../Datasets/AD/GSE63617_119_473.csv',delimiter=',')
Control=TC[0:25,:]


# 2 CDE
Sample=[30,60,89,119]
causal_net0,_ = scm(args, Control.shape[0],  Control)
print("Causal network0 over")
p_edge = np.zeros((args.stage, args.N, args.N), dtype=float)#
#TC 119*4069 0:29  30:59  60:88 89:118
for t in range(args.stage):
    if t==0:
        TC_case = TC[t:Sample[t], :]            # shape (N, sample_num)
    else:
        TC_case = TC[Sample[t-1]:Sample[t], :] 
    case_data = np.vstack([TC_case,Control])  # (maxL, N)
    causal_net,_ = scm(args, case_data.shape[0], case_data)
    p_edge[t,] = np.abs(causal_net - causal_net0)
    print("t=",t)
    print("p_edge for t over")

#neighbor
N_i_out = np.zeros((args.stage, args.N), dtype=int)
N_i_in = np.zeros((args.stage, args.N), dtype=int)
Neigh_idx_out = np.zeros((args.stage, args.N, args.N), dtype=int)
Neigh_idx_in = np.zeros((args.stage, args.N, args.N), dtype=int)

for t in range(args.stage):
    for i in range(args.N):
        # === OUT ===
        row = p_edge[t, i, :]                 # i -> j
        N_i_out[t, i] = np.count_nonzero(row) # OUT degree
        idx1 = np.argsort(-row)               # sort
        Neigh_idx_out[t, i, :] = idx1

        # === 入邻居 ===
        col = p_edge[t, :, i]                 # j -> i
        N_i_in[t, i] = np.count_nonzero(col)  # IN degree
        idx2 = np.argsort(-col)
        Neigh_idx_in[t, :, i] = idx2
stage=args.stage
N=args.N
e = 1e-6
# compute min & max per column
scaler = MinMaxScaler(feature_range=(0, 1))

H_in = np.zeros(stage, dtype=np.float64)
H_out = np.zeros(stage, dtype=np.float64)
h_out_a_t =np.zeros((stage, N), dtype=np.float64)
h_in_a_t = np.zeros((stage, N), dtype=np.float64)
h_a_t = np.zeros((stage, N), dtype=np.float64)

CDE = np.zeros(stage, dtype=np.float64)    
# compute H_in, H_out, etc.
for t in range(args.stage):
    if t==0:
        TC_case = TC[t:Sample[t], :]            # shape (N, sample_num)
    else:
        TC_case = TC[Sample[t-1]+1:Sample[t], :] 
    for i in range(N):
        # ---- out neighbors ----
        h_out_a = 0.0
        h_in_a = 0.0
        nout = int(np.squeeze(N_i_out[t, i]))
        for jj in range(nout):
            j_idx = int(Neigh_idx_out[t, i, jj])
            p_out_jj=p_edge[t, i, j_idx]#/sum(p_net_edge[t, i, Neigh_idx_out[t, i, :nout]])
            term_a = abs(p_out_jj * np.mean(TC_case[:,i]))#/(np.mean(TC[t, :, i])*nout))
            h_out_a += term_a * np.log(term_a + e)
        h_out_a_t[t,i]=-h_out_a/nout

        # ---- in neighbors ---- accumulate H_in1 for node i ----
        term_b = 0.0
        nin = int(np.squeeze(N_i_in[t, i]))
        for kk in range(nin):
            k_idx = int(Neigh_idx_in[t, kk, i])
            p_in_kk=p_edge[t, k_idx, i]
            TC_kk=np.mean(TC_case[:,k_idx])
            term_b= abs(p_in_kk * TC_kk)
            h_in_a += term_b * np.log(term_b + e)
        h_in_a_t[t,i]=-h_in_a/nin
        h_a_t[t,i]=h_in_a_t[t,i]+h_out_a_t[t,i]

    # normalize / finalize for this t
    H_out[t] = np.mean(h_out_a_t[t,:])
    H_in[t] = np.mean(h_in_a_t[t,:])   
    CDE[t] = H_in[t] + H_out[t]

# 3 smooth（or not）
CDE_smooth = smooth(CDE)
print("run over")

# time
end_time = time.perf_counter()
elapsed = end_time - start_time
print(f"\n✅ Total execution time: {elapsed:.2f} seconds")

# 4 plot
Tp1=1;b1 = 2
r_values = np.linspace(1, 4, args.stage)
plt.figure(figsize=(8, 6))
plt.plot(r_values, CDE, 'b-*', linewidth=2.5, label='Causal embedding entropy')
plt.plot(r_values[Tp1], CDE[Tp1], 'rp', markersize=13, markerfacecolor='red')
plt.plot(r_values[b1], CDE[b1], '.r', markersize=25)
plt.legend(['Causal embedding entropy', 'Tipping point', 'Cell fate decision'], fontsize=12)
plt.text(r_values[b1]+0.0005, CDE[b1]+0.0002, r'$\leftarrow$Cell fate decision',
    ha='left', fontsize=10, color='red', fontweight='bold'
)
plt.text(r_values[Tp1]+0.0005, CDE[Tp1]+0.0002,
    r'$\leftarrow$Tipping point',    ha='left', fontsize=10, color='red', fontweight='bold')
plt.plot([r_values[Tp1], r_values[Tp1]], [0.235, CDE[Tp1]], 'r--', linewidth=1)
plt.plot([r_values[b1], r_values[b1]], [0.235, EI[b1]], 'b--', linewidth=1)
plt.xlabel("Cell state",fontsize=20)
plt.ylabel("CDE",fontsize=20)
plt.title("The Delay causal entropy of Cell differentiation",fontsize=20)
plt.tick_params(axis='both', labelsize=15)
plt.ylim(0.236, 0.253) 
plt.xticks(r_values, ['stage1', 'stage2', 'stage3', 'stage4'], fontsize=12)
#plt.grid(True)
plt.box(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(9, 6))
ax = plt.axes(projection='3d')
X, Y = np.meshgrid(np.arange(h_a_t.shape[1]), np.arange(h_a_t.shape[0]))
ax.plot_surface(X, Y, h_in_a_t, cmap='viridis', linewidth=0, antialiased=True)
#ax.plot_wireframe(X, Y, h_a_t, color='viridis', rstride=10, cstride=10)
#ax.contourf(X, Y, h_a_t, zdir='z', offset=np.min(h_a_t), cmap='viridis')
ax.set_xlabel('Genes', fontsize=12)
ax.set_ylabel('Cell state', fontsize=12)
ax.set_zlabel('CDE', fontsize=12)
plt.yticks(([0., 1., 2., 3.]), ['stage1', 'stage2', 'stage3', 'stage4'], fontsize=12)
ax.set_title('The Delay causal entropy of Cell differentiation', fontsize=12)
plt.show()
