#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 26 14:46:56 2017
@author: luohao
Modified for ICPR TVRID
"""

import numpy as np
import torch

def re_ranking(probFea, galFea, k1=20, k2=6, lambda_value=0.3):
    """
    Re-ranking function as proposed in:
    "Re-ranking Person Re-identification with k-reciprocal Encoding"
    Zhong et al. CVPR 2017
    
    Args:
        probFea: Query features (M, dim)
        galFea: Gallery features (N, dim)
        k1, k2, lambda_value: Hyperparameters
    Returns:
        dists: Refined distance matrix (M, N)
    """
    # If inputs are tensors, convert to numpy
    if isinstance(probFea, torch.Tensor):
        probFea = probFea.cpu().numpy()
    if isinstance(galFea, torch.Tensor):
        galFea = galFea.cpu().numpy()

    query_num = probFea.shape[0]
    all_num = query_num + galFea.shape[0]
    feat = np.append(probFea, galFea, axis=0)
    
    # Normalize
    # Fix: Add epsilon to avoid division by zero if feature is all zeros
    norm = np.linalg.norm(feat, axis=1, keepdims=True)
    norm[norm < 1e-6] = 1e-6 # Avoid division by zero
    feat = feat / norm

    # Jaccard Distance
    # dist = 1 - np.dot(feat, feat.T) # This can be slightly > 1 due to precision, causing sqrt issues if used later
    # Use cdist for safer Euclidean-based distance (though re-ranking uses cosine-like logic)
    # But sticking to original implementation logic:
    dist = 1 - np.dot(feat, feat.T)
    dist = np.clip(dist, 0, 1) # Ensure valid range
    
    original_dist = dist.copy()
    gallery_num = dist.shape[0]
    
    # FIX: Robust normalization
    max_vals = np.max(original_dist, axis=0)
    max_vals[max_vals == 0] = 1.0 # Avoid division by zero
    original_dist = np.transpose(original_dist / max_vals)
    
    # Use float32 instead of float16 for stability
    V = np.zeros_like(original_dist).astype(np.float32)
    initial_rank = np.argsort(original_dist).astype(np.int32)

    query_num = query_num
    all_num = gallery_num

    for i in range(all_num):
        # k-reciprocal neighbors
        forward_k_neigh_index = initial_rank[i, :k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, :k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        k_reciprocal_expansion_index = k_reciprocal_index
        for j in range(len(k_reciprocal_index)):
            candidate = k_reciprocal_index[j]
            candidate_forward_k_neigh_index = initial_rank[candidate, :int(np.around(k1 / 2)) + 1]
            candidate_backward_k_neigh_index = initial_rank[candidate_forward_k_neigh_index,
                                               :int(np.around(k1 / 2)) + 1]
            fi_candidate = np.where(candidate_backward_k_neigh_index == candidate)[0]
            candidate_k_reciprocal_index = candidate_forward_k_neigh_index[fi_candidate]
            if len(np.intersect1d(candidate_k_reciprocal_index, k_reciprocal_index)) > 2 / 3 * len(
                    candidate_k_reciprocal_index):
                k_reciprocal_expansion_index = np.append(k_reciprocal_expansion_index, candidate_k_reciprocal_index)

        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

    original_dist = original_dist[:query_num, ]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
    del V_qe
    del initial_rank

    invIndex = []
    for i in range(gallery_num):
        invIndex.append(np.where(V[:, i] != 0)[0])

    jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)

    for i in range(query_num):
        temp_min = np.zeros(shape=[1, gallery_num], dtype=np.float32)
        indNonZero = np.where(V[i, :] != 0)[0]
        indImages = [invIndex[ind] for ind in indNonZero]
        for j in range(len(indNonZero)):
            temp_min[0, indImages[j]] = temp_min[0, indImages[j]] + np.minimum(V[i, indNonZero[j]],
                                                                               V[indImages[j], indNonZero[j]])
        jaccard_dist[i] = 1 - temp_min / (2 - temp_min)

    final_dist = jaccard_dist * (1 - lambda_value) + original_dist * lambda_value
    del original_dist
    del V
    del jaccard_dist
    final_dist = final_dist[:query_num, query_num:]
    return final_dist
