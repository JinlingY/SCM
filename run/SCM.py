import numpy as np
from numpy.linalg import pinv, norm
from scipy.stats import ttest_ind
from scipy.integrate import odeint  # or solve_ivp
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from typing import Tuple
from numpy.linalg import pinv
import numpy as np
from typing import Optional, Tuple, List
from numba import njit
from utils import partialcorr,CausalNet_judge 
import argparse


def delay_embedding(args, data, embedding_dim, N, lag):
    data = np.array(data)
    maxL = data.shape[0]
    m = maxL - (embedding_dim - 1) * lag
    embedded_data = np.zeros((m, embedding_dim, N))
    for i in range(N):
        for p in range(m):
            for q in range(embedding_dim):
               embedded_data[p, q, i] = data[p+embedding_dim - 1 - (q) * lag, i]
    #embedded_data = embedded_data[:, ::-1]
    return embedded_data

def Neighbor(LL):
    d = LL.shape[0]
    N = LL.shape[2]
    MM = np.zeros((d, d, N))
    for i in range(N):
        for r in range(d):
            for s in range(r, d):
                # Euclidean distance between two delay-embedding vectors
                MM[r, s, i] = np.linalg.norm(LL[r, :, i] - LL[s, :, i])
        # MATLAB: MM(:,:,i) = MM(:,:,i) + MM(:,:,i)'
        MM[:, :, i] = MM[:, :, i] + MM[:, :, i].T
    return MM

def Cond_select(N, Condi_NN, C1):
    C = np.zeros(N)
    for i in range(N):
        C[i] = np.mean(C1[:, i])
    # sort in descending order
    id_sorted = np.argsort(-C)   # negative for descending
    cond_node = id_sorted[:Condi_NN]
    return cond_node

def Smapping_xy(args, maxL, PL, G, LL, MM):
    maxfdelay=args.maxfdelay
    fdelay = np.arange(0, maxfdelay + 1)
    cy = np.arange(maxfdelay, maxfdelay + PL)  # MATLAB: maxfdelay+1 : maxfdelay+PL

    theta = 0.001
    C1 = np.zeros((args.N, args.N))
    PCC1 = np.zeros((len(fdelay), args.N, args.N))
    X_Y = np.zeros((args.N, args.N, len(fdelay), PL), dtype=np.float32)
    nn=args.nn
    for i in range(args.N):
        for j in range(args.N):
            if i == j: 
                continue

            sh = int(np.floor(np.random.rand() * (maxL - (args.E - 1) * args.tau - maxfdelay - PL)))

            for c in range(len(fdelay)):
                mx = np.arange(maxfdelay + sh, maxfdelay + PL + sh)  # library index

                for r in range(PL):
                    px = r + fdelay[c]  # prediction index

                    MX = MM[mx, px, j]  # distance list
                    IX = np.zeros(nn, dtype=int)
                    sorted_idx = np.argsort(MX)
                    valid_mask = MX != 0
                    if not np.any(valid_mask):
                        continue
                    
                    t = np.argmax(MX[sorted_idx] != 0)  # 第一个非零

                    tt = 0
                    fd_offset = 0
                    # 非时间邻近过滤 abs(ind+maxfdelay+sh - px) > NB
                    while tt < (nn) and (t + fd_offset) < len(sorted_idx):
                        IX[tt] = sorted_idx[t + fd_offset]
                        #if abs(candidate + maxfdelay + sh - px) <= 0:
                        #    fd_offset += 1
                        #    continue
                        #IX[tt] = candidate #+ maxfdelay + sh
                        tt += 1
                        fd_offset += 1
                    #IX = IX[IX > 0]
                    if len(IX) < nn:
                        continue

                    #d = MX[IX - (maxfdelay + sh)]
                    sumd=0
                    d = np.zeros(args.E+1)
                    for b in range(args.E+1):
                        d[b] = MX[IX[b]]                        
                    sumd = np.sum(d)
                    #if sumd == 0:
                    #    continue
                    B = np.zeros(args.E+1)
                    A = np.zeros((args.E+1, args.E + 1))
                    w = np.zeros(args.E+1)

                    for b in range(args.E+1):
                        w[b] = np.exp(-theta * d[b] / (sumd / (args.E+1)))
                        B[b] = w[b] * LL[IX[b], 0, i]

                        
                        for s in range(args.E):
                            A[b, 0] = w[b]
                            A[b, s + 1] = w[b] * LL[IX[b], s, i]

                    AA = pinv(A)#np.linalg.pinv

                    for b in range(args.E+1):
                        AA[:, b] = np.abs(AA[:, b]) / np.sum(np.abs(AA[:, b]))

                    Ccoef = AA @ B

                    sumY = 0
                    for s in range(args.E + 1):
                        if s <= 1:
                            sumY += Ccoef[s]
                        if s > 1:
                            sumY += Ccoef[s] * LL[r, s - 1, j]#G[r+s-1, j]#

                    X_Y[i, j, c, r] = sumY

                rXY = np.corrcoef(X_Y[i, j, c, :], G[cy, i])
                PCC1[c, i, j] = abs(rXY[0, 1])

            C1[i, j] = np.max(PCC1[:, i, j])

    return C1, X_Y, PCC1

def Smapping_xzy(args, maxL, PL, G, LL, cond_node, X_Y, PCC1):
    maxfdelay=args.maxfdelay
    Condi_NN = args.Condi_NN
    N=args.N
    E=args.E
    maxL=maxL
    tau=args.tau
    nn=args.nn

    fdelay = np.arange(0, maxfdelay + 1)
    cy = np.arange(maxfdelay, maxfdelay + PL)
    theta = 0.001
    
    X_Z_Y = np.zeros((N, N, N, len(fdelay), PL), dtype=np.float32)
    PCC2 = np.zeros((len(fdelay), N, N, N))
    C2 = np.zeros((N, N, N))
    sh = int(np.floor(np.random.rand() * (maxL - (E - 1) * tau - maxfdelay - PL)))
    mx = np.arange(maxfdelay + sh, maxfdelay + PL + sh)
    for j in range(N):
        for i in range(Condi_NN):
            if j == cond_node[i]:
                continue
            mid1 = np.argmax(PCC1[:, cond_node[i], j])
            P = X_Y[cond_node[i], j, mid1, :]
            PP = np.concatenate([    
                np.zeros(((E - 1) * tau + maxfdelay, 1)),
                P.reshape(-1, 1),   # 确保 P 是列向量
                np.zeros((maxL - PL - (E - 1) * tau - maxfdelay, 1))
            ], axis=0)
            LLP = delay_embedding(args, PP, E, 1, tau)
            MMP = Neighbor(LLP)
            for k in range(N):
                if k == cond_node[i] or k == j:
                    continue
                
                for c in range(len(fdelay)):
                    for r in range(PL):
                        px = r + fdelay[c]
                        MX = MMP[mx, px][:, 0]
                        IX = np.zeros(nn, dtype=int)
                        sorted_idx = np.argsort(MX)

                        # 找到非零的 library 距离索引
                        valid_mask = MX != 0
                        if not np.any(valid_mask):
                            continue
                        
                        t = np.argmax(MX[sorted_idx] != 0)  # 第一个非零

                        tt = 0
                        fd_offset = 0
                        # 非时间邻近过滤 abs(ind+maxfdelay+sh - px) > NB
                        while tt < (nn) and (t + fd_offset) < len(sorted_idx):
                            IX[tt] = sorted_idx[t + fd_offset]
                            #if abs(candidate + maxfdelay + sh - px) <= 0:
                            #    fd_offset += 1
                            #    continue
                            #IX[tt] = candidate #+ maxfdelay + sh
                            tt += 1
                            fd_offset += 1
                        IX = IX[IX > 0]
                        if len(IX) < nn:
                            continue

                        #d = MX[IX - (maxfdelay + sh)]
                        sumd=0
                        d = np.zeros(E + 1)
                        for b in range(E + 1):
                            d[b] = MX[IX[b]]                        
                        sumd = np.sum(d)

                        B = np.zeros(E + 1)
                        A = np.zeros((E + 1, E + 1))
                        w = np.zeros(E + 1)
                        for b in range(E + 1):
                            w[b] = np.exp(-theta * d[b] / (sumd /(E + 1)))
                            B[b] = w[b] * LL[IX[b], 0, k]
                            A[b, 0] = w[b]
                            for s in range(E):
                                A[b, s + 1] = w[b] * LL[IX[b], s, k]
                        AA = pinv(A)
                        for b in range(AA.shape[1]):
                            AA[:, b] = np.abs(AA[:, b]) / np.sum(np.abs(AA[:, b]))

                        Ccoef = AA @ B
                        sumY = 0
                        for s in range(E + 1):
                            if s <= 1:
                                sumY += Ccoef[s]
                            if s > 1:
                                sumY += Ccoef[s] * LL[r, s - 1, cond_node[i]]#G[r+s-1, cond_node[i]]###LLP[r, s - 1]#

                        X_Z_Y[k, cond_node[i], j, c, r] = sumY

                    PC = np.corrcoef(X_Z_Y[k, cond_node[i], j, c, :], G[cy, k])
                    PCC2[c, k, cond_node[i], j] = abs(PC[0, 1])

                C2[k, cond_node[i], j] = np.max(PCC2[:, k, cond_node[i], j])

    return C2, X_Z_Y, PCC2

def partial_corr(x, y, z=None):
    """
    x: (T,) 目标变量
    y: (T,) 另一变量
    z: (T, k) 控制变量，可为 None
    """

    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y).reshape(-1, 1)

    if z is None:
        z = np.ones((len(x), 1))   # only intercept
    else:
        z = np.column_stack([np.ones(len(z)), z])  # add intercept

    # residual of x after regressing on z
    beta_x = np.linalg.lstsq(z, x, rcond=None)[0]
    resid_x = x - z @ beta_x

    # residual of y after regressing on z
    beta_y = np.linalg.lstsq(z, y, rcond=None)[0]
    resid_y = y - z @ beta_y

    # Pearson correlation of residuals
    corr = np.corrcoef(resid_x.ravel(), resid_y.ravel())[0, 1]
    return corr

def Partial_Smapping(args, PL, cond_node, G, X_Y, X_Z_Y, PCC1, PCC2):
    N=args.N
    cy = np.arange(args.maxfdelay, args.maxfdelay + PL)
    PPC3 = np.zeros((N, N, args.Condi_NN))
    PPC = np.zeros((N, N))
    for j in range(N):          # for j = 1:N
        for i in range(N):      # for i = 1:N
            if i == j:
                continue
            PA = None
            PPA = np.zeros((PL, 1))
            PPC_matrix = 0
            for k in range(args.Condi_NN):   # for k = 1:Condi_NN
                ck = cond_node[k]
                # if cond_node(k)~=j && cond_node(k)~=i
                if ck == j and ck == i:
                    continue
                # [~,mid1] = max(PCC1(:,cond_node(k),j));  （mid1没使用）
                mid1 = np.argmax(PCC1[:, ck, j])
                # [mv,mid2] = max(PCC2(:,i,cond_node(k),j));
                mid2 = np.argmax(PCC2[:, i, ck, j])
                # PPA = X_Z_Y(:,mid2,i,k,j);
                PPA = X_Z_Y[ i, ck, j, mid2, :].reshape(-1, 1)
                # PA = [PA PPA]
                if PA is None:
                    PA = PPA.copy()
                else:
                    PA = np.hstack([PA, PPA])
                #partialcorr(G(cy,i), X_Y(:,mid2,i,j), PPA)

                x = G[cy, i].flatten()
                y = X_Y[i, j, mid1, :].flatten()
                z = PA
                PPC_matrix = partial_corr(x, y, z)
                PPC3[i, j, k] = abs(PPC_matrix)
            PPC[i, j] = max(PPC3[i, j, :])# abs(PPC_matrix)#
            print(f"i={i}, j={j},PPC={PPC[i, j]}")
    return PPC

def Partial_Smapping1(args, PL, cond_node, G, X_Y, X_Z_Y, PCC1, PCC2):
    N=args.N
    cy = np.arange(args.maxfdelay, args.maxfdelay + PL)
    PPC3 = np.zeros((N, N))
    for j in range(N):
        for i in range(N):
            if i == j:
                continue
            PPC_value = 0
            PA_list = []
            for k in range(args.Condi_NN):
                if cond_node[k] != j and cond_node[k] != i:
                    continue
                mid1 = np.argmax(PCC1[:, cond_node[k], j])
                mid2 = np.argmax(PCC2[:, i, cond_node[k], j])
                PPA = X_Z_Y[:, mid2, i, k, j]
                PA_list.append(PPA)
                PA = np.stack(PA_list, axis=1) if PA_list else None
                PPC_value,_ = partialcorr(G[cy, i].reshape(-1, 1), X_Y[:, mid1, i, j].reshape(-1, 1), PA.reshape(-1, 1))
            PPC3[i, j] = abs(PPC_value)
            print(f"i={i}, j={j},PPC={PPC3[i, j]}")
    return PPC3

def scm(args, maxL, G):   
    maxL=maxL
    maxfdelay=args.maxfdelay
    E=args.E
    tau=args.tau
    N=args.N
    NN=args.Condi_NN
    nn=args.nn

    # d * E * N
    PL=maxL-maxfdelay-E
    LL = delay_embedding(args, G, E, N, tau)
    MM = Neighbor(LL)

    # Step 1: X → Y
    C1, X_Y, PCC1 = Smapping_xy(args, maxL, PL, G, LL, MM)
    
    # Select conditional nodes
    cond_node = Cond_select(N, NN, C1)
    # Step 2: X,Z → Y
    C2, X_Z_Y, PCC2 = Smapping_xzy(args, maxL, PL, G, LL, cond_node, X_Y, PCC1)
    # Step 3: Partial mapping
    causal_index = Partial_Smapping(args, PL, cond_node, G, X_Y, X_Z_Y, PCC1, PCC2)
    Net_causal=CausalNet_judge(causal_index)
    return causal_index,Net_causal
