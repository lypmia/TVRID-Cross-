import numpy as np
from scipy.spatial.distance import cdist

def re_ranking(probFea, galFea, k1, k2, lambda_value, local_distmat=None, only_local=False):
    # probFea: [M, D], galFea: [N, D]
    query_num = probFea.shape[0]
    all_num = query_num + galFea.shape[0]
    
    # If probFea and galFea are the same (all-vs-all)
    if np.array_equal(probFea, galFea):
        feat = probFea
        query_num = feat.shape[0]
        all_num = query_num
    else:
        feat = np.append(probFea, galFea, axis=0)

    feat = feat.astype(np.float32)

    if local_distmat is None:
        print('computing original distance')
        # Cosine distance
        # Assuming feat is normalized
        original_dist = 1 - np.matmul(feat, feat.T)
        original_dist = np.power(original_dist, 2).astype(np.float32)
        original_dist = np.transpose(1. * original_dist / np.max(original_dist, axis=0))
        V = np.zeros_like(original_dist).astype(np.float32)
        initial_rank = np.argsort(original_dist).astype(np.int32)
        
        query_num = probFea.shape[0]
        if np.array_equal(probFea, galFea):
            all_num = query_num
        else:
            all_num = query_num + galFea.shape[0]
            
        original_dist = original_dist[:query_num, :]
        if not np.array_equal(probFea, galFea):
            # If cross set, we need full N x N
            # But here we computed all-vs-all
            original_dist = 1 - np.matmul(feat, feat.T)
            original_dist = np.power(original_dist, 2).astype(np.float32)
            original_dist = np.transpose(1. * original_dist / np.max(original_dist, axis=0))
            V = np.zeros_like(original_dist).astype(np.float32)
            initial_rank = np.argsort(original_dist).astype(np.int32)
            all_num = feat.shape[0]
    else:
        print('using local distance')
        original_dist = local_distmat
        initial_rank = np.argsort(original_dist).astype(np.int32)
        V = np.zeros_like(original_dist).astype(np.float32)
        all_num = original_dist.shape[0]

    print('starting re_ranking')
    for i in range(all_num):
        # k-reciprocal neighbors
        forward_k_neigh_index = initial_rank[i, :k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, :k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        k_reciprocal_expansion_index = k_reciprocal_index
        for j in range(len(k_reciprocal_index)):
            candidate = k_reciprocal_index[j]
            candidate_forward_k_neigh_index = initial_rank[candidate, :int(np.round(k1 / 2)) + 1]
            candidate_backward_k_neigh_index = initial_rank[candidate_forward_k_neigh_index,
                                               :int(np.round(k1 / 2)) + 1]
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
    for i in range(all_num):
        invIndex.append(np.where(V[:, i] != 0)[0])

    jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)

    for i in range(query_num):
        temp_min = np.zeros(shape=[1, all_num], dtype=np.float32)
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
    final_dist = final_dist[:query_num, :]
    return final_dist
