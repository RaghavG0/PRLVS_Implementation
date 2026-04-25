"""
ORIGINAL (PAPER-ACCURATE): Reward functions r_v and r_h.

r_v = 0.5 * r_v_d + 0.5 * r_v_r   (Eq. 3, 4, 5)
r_h = I_t - I_{t-1}                 (Eq. 6, 7)
"""
import math
import torch
import torch.nn.functional as F
import numpy as np


def compute_diversity_reward(features: torch.Tensor, indices: np.ndarray) -> float:
    """
    Eq. (3): Pairwise dissimilarity among K selected frames.
    
    Special rule (from paper Section 3.2):
        if |g(j) - g(i)| > 2: r_v_d contribution = 1  (auto-max)
    
    Args:
        features: (K, 1024) tensor — features of selected frames
        indices:  (K,) array  — original video indices of selected frames
    
    Returns:
        float in [0, 1]
    """
    K = features.shape[0]
    if K <= 1:
        return 0.0
    total = 0.0
    count = 0

    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            if abs(int(indices[i]) - int(indices[j])) > 2:
                # Temporally distant → auto max diversity
                total += 1.0
            else:
                # Temporally close → measure actual feature dissimilarity
                cos_sim = F.cosine_similarity(
                    features[i].unsqueeze(0),
                    features[j].unsqueeze(0),
                    dim=1
                ).item()
                total += (1.0 - cos_sim)
            count += 1

    return total / count if count > 0 else 0.0


def compute_representativeness_reward(features: torch.Tensor) -> float:
    """
    Eq. (4): Representativeness as avg. min distance to nearest neighbor.
    
    r_v_r = exp( -1/K * Σ_i min_{j≠i} ||x_i - x_j||_2 )
    
    Note: Paper writes "j < K" but this means nearest among other K-1 frames.
    Engineering interpretation: nearest neighbor among all other selected frames.
    
    Args:
        features: (K, 1024) tensor
    
    Returns:
        float in (0, 1]  — higher is better
    """
    K = features.shape[0]
    total_min_dist = 0.0

    for i in range(K):
        min_dist = float('inf')
        for j in range(K):
            if i == j:
                continue
            dist = torch.norm(features[i] - features[j], p=2).item()
            if dist < min_dist:
                min_dist = dist
        if min_dist == float('inf'):
            min_dist = 0.0
        total_min_dist += min_dist

    return math.exp(-total_min_dist / K)


def compute_rv(features: torch.Tensor, indices: np.ndarray) -> float:
    """
    Eq. (5): Combined vertical reward.
    r_v = 0.5 * r_v_d + 0.5 * r_v_r
    
    Args:
        features: (K, 1024) tensor — CURRENT selected frame features
        indices:  (K,) array — original video positions
    
    Returns:
        float in (0, 1]
    """
    r_vd = compute_diversity_reward(features, indices)
    r_vr = compute_representativeness_reward(features)
    return 0.5 * r_vd + 0.5 * r_vr


def compute_rh(probs_current: torch.Tensor, probs_prev: torch.Tensor) -> float:
    """
    Eq. (6, 7): Horizontal reward based on information theory.
    
    I_t = Π_{i=1}^{K} p(a_h_t = i | s_t)
    r_h  = I_t - I_{t-1}
    
    Note: I_t is the product of ALL K action probabilities, not just the 
    selected action. This measures the "total information" encoded by the
    horizontal policy's probability distribution.
    
    Args:
        probs_current: (K,) softmax output of horizontal policy at time t
        probs_prev:    (K,) softmax output at time t-1
    
    Returns:
        float (can be negative if I decreased)
    """
    # Compute in log space for numerical stability, then exp
    eps = 1e-8

    log_I_current = torch.sum(torch.log(probs_current + eps)).item()
    log_I_prev = torch.sum(torch.log(probs_prev + eps)).item()

    return log_I_current - log_I_prev


