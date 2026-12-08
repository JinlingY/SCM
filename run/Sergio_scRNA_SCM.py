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

parser = argparse.ArgumentParser('Delay causal entropy')
parser.add_argument('--N', type=float, default=100, help="number of variables.")
parser.add_argument('--E', type=float, default=3, help="dimension of delay embedding.")
parser.add_argument('--tau', type=float, default=1, help="time delay.")
parser.add_argument('--Condi_NN', type=float, default=10, help="number of neighbors.")
parser.add_argument('--sample_num', type=float, default=100, help="number of samples at each stage/ time point.")
parser.add_argument('--stage', type=float, default=7, help="number of stages of time series dataset.")
parser.add_argument('--stage0', type=float, default=100, help="number of samples of Control dataset.")
parser.add_argument('--maxfdelay', type=float, default=3, help="input length of window.")
parser.add_argument('--nn', type=float, default=4, help="input length of window.")
parser.add_argument('--beta', type=float, default=0.3, help="coupled strength.")
parser.add_argument('--dt', type=float, default=0.001, help="coupled strength.")
args = parser.parse_args()

start_time = time.perf_counter()
##setting path
target_dir = r"/.../SCM"
os.chdir(target_dir)

## 1  import data
df = pd.read_csv(r'/.../Datasets/differentiation_graph_7.tab', sep='\t', header=None)
bMat = df.values  #celltype bifurcation graph
input_file_targets=r'/.../Datasets/differentiation_input_GRN.txt'
input_file_regs=r'/.../Datasets/differentiation_input_MRs_7state.txt'

ground_truth, ground_strength, edge_info = parse_grn_file(input_file_targets)
TC, Control, expr_clean_dif,sim = generate_sergio_dynamics(bMat, input_file_targets, input_file_regs, control_stage=0, 
                             num_genes=100, num_bins=7, num_cells=100,
                             noise_params=0.8, decays=0.8, sampling_state=1,
                             noise_params_splice=0.2, splice_ratio=2, shared_coop_state=2)

## 2  CDE
maxL = args.sample_num + args.sample_num
maxL0 = args.sample_num
p_edge,E_Field, H_out, H_in, CDE, h_in_a_t, h_out_a_t, h_a_t, Neigh_idx_in, Neigh_idx_out = causal_embedding_entropy(args, TC=TC,Control=Control, maxL=maxL, maxL0=maxL0)
np.save("/.../p_edge.npy", p_edge)
np.save("/.../TC_cell.npy", TC)

# 3 smooth（or not）
CDE_smooth = smooth(CDE)
print("run over")

# time
end_time = time.perf_counter()
elapsed = end_time - start_time
print(f"\n✅ Total execution time: {elapsed:.2f} seconds")

# 4 plot
Tp1=1;b1 = 2
r_values = np.linspace(1, 7, args.stage)
plt.figure(figsize=(8, 6))
plt.plot(r_values, CDE, 'b-*', linewidth=2.5, label='Delay causal entropy')
plt.plot(r_values[Tp1], CDE[Tp1], 'rp', markersize=13, markerfacecolor='red')
plt.plot(r_values[b1], CDE[b1], '.r', markersize=25)
plt.legend(['Delay causal entropy', 'Tipping point', 'Cell differentiation'], fontsize=12)
plt.text(r_values[b1]+0.05, CDE[b1]-0.011, r'$\leftarrow$Cell differentiation',
    ha='left', fontsize=10, color='red', fontweight='bold'
)
plt.text(r_values[Tp1]+0.05, CDE[Tp1]+0.01,
    r'$\leftarrow$Tipping point',    ha='left', fontsize=10, color='red', fontweight='bold')
plt.plot([r_values[Tp1], r_values[Tp1]], [-6.4, CDE[Tp1]], 'r--', linewidth=1)
plt.plot([r_values[b1], r_values[b1]], [-6.4, CDE[b1]], 'b--', linewidth=1)
plt.xlabel("Cell state",fontsize=20)
plt.ylabel("DCE",fontsize=20)
plt.title("The CDE score of Cell differentiation",fontsize=20)
plt.tick_params(axis='both', labelsize=15)
plt.ylim(-6.4, 0.5) 
plt.grid(False)
plt.box(True)
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(np.log1p(expr_clean_dif[:, :300]), cmap="viridis")
plt.title("Simulated scRNA-seq (log1p scale)")
plt.xlabel("Cells (first 300)")
plt.ylabel("Genes")
plt.show()