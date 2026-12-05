import torch
import numpy as np
import warnings

def stable_cumsum(arr, dim=None, rtol=1e-05, atol=1e-08):

    if dim is None:
        arr = arr.flatten()
        dim = 0
    out = torch.cumsum(arr, dim=dim, dtype=torch.float64)
    expected = torch.sum(arr, dim=dim, dtype=torch.float64)
    if not torch.all(torch.isclose(out.take(torch.Tensor([-1]).long().to(arr.device)),
                                   expected, rtol=rtol,
                                   atol=atol, equal_nan=True)):
        warnings.warn('cumsum was found to be unstable: '
                      'its last element does not correspond to sum',
                      RuntimeWarning)
    return out

def _kmeans_plusplus(X,
                     n_clusters,
                     random_state,
                     pairwise_distance,
                     n_local_trials=None):

    n_samples, n_features = X.shape

    generator = torch.Generator(device=str(X.device))
    generator.manual_seed(random_state)

    centers = torch.empty((n_clusters, n_features), dtype=X.dtype, device=X.device)

    if n_local_trials is None:

        n_local_trials = 2 + int(np.log(n_clusters))

    center_id = torch.randint(n_samples, (1,), generator=generator, device=X.device)

    indices = torch.full((n_clusters,), -1, dtype=torch.int, device=X.device)
    centers[0] = X[center_id]
    indices[0] = center_id

    closest_dist_sq = pairwise_distance(
        centers[0, None], X)
    current_pot = closest_dist_sq.sum()

    for c in range(1, n_clusters):

        rand_vals = torch.rand(n_local_trials, generator=generator, device=X.device) * current_pot

        candidate_ids = torch.searchsorted(stable_cumsum(closest_dist_sq),
                                           rand_vals)

        torch.clip(candidate_ids, None, closest_dist_sq.numel() - 1,
                   out=candidate_ids)

        distance_to_candidates = pairwise_distance(
            X[candidate_ids], X)

        torch.minimum(closest_dist_sq, distance_to_candidates,
                      out=distance_to_candidates)
        candidates_pot = distance_to_candidates.sum(dim=1)

        best_candidate = torch.argmin(candidates_pot)
        current_pot = candidates_pot[best_candidate]
        closest_dist_sq = distance_to_candidates[best_candidate]
        best_candidate = candidate_ids[best_candidate]

        centers[c] = X[best_candidate]
        indices[c] = best_candidate

    return centers, indices
