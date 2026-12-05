import torch
import torch.nn.functional as F
import torch.distributed as dist

class BasicClustering:
    def __init__(self,
                 n_clusters,
                 init='k-means++',
                 n_init=10,
                 random_state=0,
                 max_iter=300,
                 tol=1e-4,
                 distributed=False,
                 verbose=True):

        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.cluster_centers_ = None
        self.init = init
        self.random_state = random_state
        self.is_root_worker = True if not dist.is_initialized() else (dist.get_rank() == 0)
        self.verbose = verbose and self.is_root_worker
        self.distributed = distributed and dist.is_initialized()
        if verbose and self.distributed and self.is_root_worker:
            print('Perform K-means in distributed mode.')
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.rank = dist.get_rank() if self.distributed else 0

    def fit_predict(self, X):
        pass

    def distributed_sync(self, tensor):
        tensors_gather = [torch.ones_like(tensor)
                          for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
        output = torch.stack(tensors_gather)
        return output

def pairwise_cosine(x1: torch.Tensor, x2: torch.Tensor, pairwise=True):
    x1 = F.normalize(x1)
    x2 = F.normalize(x2)
    if not pairwise:
        return (1 - (x1 * x2).sum(dim=1))
    return 1 - x1.mm(x2.T)

def pairwise_euclidean(x1: torch.Tensor, x2: torch.Tensor, pairwise=True):
    if not pairwise:
        return ((x1 - x2) ** 2).sum(dim=1).sqrt()
    return torch.cdist(x1, x2, p=2.)
