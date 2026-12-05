import numpy as np
import torch
from evaluation import test as evaluate_clustering
from torch.nn import functional as F

def compute_nrcr_loss(latent_representations, base_gradient_response, rank, temperature=0.5, eps=1e-8):

    batch_size = latent_representations.size(0)

    U, S, Vt = torch.linalg.svd(base_gradient_response, full_matrices=False)

    k = min(rank, Vt.size(0))

    Uk = U[:, :k]
    Sk = S[:k]
    Vk = Vt[:k, :]
    low_rank_gradient_response = (Uk * Sk) @ Vk
    low_rank_gradient_response = F.normalize(low_rank_gradient_response, dim=1, eps=eps)
    gradient_relation_weights = low_rank_gradient_response @ low_rank_gradient_response.T
    self_relation_mask = torch.eye(batch_size, device=latent_representations.device).bool()

    gradient_relation_weights = F.softmax(gradient_relation_weights / temperature, dim=1)

    gradient_relation_weights = gradient_relation_weights.masked_fill(self_relation_mask, 0.0)

    gradient_relation_weights = gradient_relation_weights / (gradient_relation_weights.sum(dim=1, keepdim=True) + eps)

    normalized_latent_representations = F.normalize(latent_representations, dim=1, eps=eps)
    latent_similarity = normalized_latent_representations @ normalized_latent_representations.T / temperature
    log_latent_relation = F.log_softmax(latent_similarity, dim=1)

    nrcr_loss = -(gradient_relation_weights * log_latent_relation).sum(dim=1).mean()

    return nrcr_loss, latent_similarity, gradient_relation_weights

def build_cross_temporal_gradient_propagation(
        current_optimization_response, historical_optimization_response):

    current_response_norm = F.normalize(current_optimization_response, p=2, dim=1, eps=1e-8)
    historical_response_norm = F.normalize(historical_optimization_response, p=2, dim=1, eps=1e-8)

    gradient_relation = torch.matmul(current_response_norm, historical_response_norm.T)
    gradient_relation = F.softmax(gradient_relation, dim=1)

    k = max(1, gradient_relation.size(1) // 4)
    topk_values, topk_indices = torch.topk(gradient_relation, k=k, dim=1)
    sparse_propagation = torch.zeros_like(gradient_relation)
    sparse_propagation.scatter_(1, topk_indices, topk_values)

    propagation_matrix = F.normalize(sparse_propagation, p=1, dim=1)

    return propagation_matrix


class SCMGTrainer:
    def __init__(self, model, optimizer, *, rank, use_cuda=False, view_num=2, alpha=1, beta=1):
        if type(rank) is not int or rank < 1:
            raise ValueError("R must be a positive integer")
        self.rank = rank
        self.model = model
        self.optimizer = optimizer
        self.use_cuda = use_cuda
        self.view_num = view_num
        self.alpha = alpha
        self.beta = beta

        self.historical_latent_memory = [{} for _ in range(self.view_num)]
        self.historical_response_memory = [{} for _ in range(self.view_num)]


    def _kl_normal_loss(self, mean, logvar):
        kl_values = -0.5 * (1 + logvar - mean.pow(2) - logvar.exp())
        kl_means = torch.mean(kl_values, dim=0)
        kl_loss = torch.sum(kl_means)
        return kl_loss

    def train(self, data_loader, evaluation_loader, epochs, n_clusters):
        all_view_results = {}

        for v in range(self.view_num):
            print('-' * 30)
            print(f'Current is {v}-th view')
            print('-' * 30)

            for epoch in range(epochs):
                VAE_loss = 0.
                loss_rec = 0.
                self.model.train()

                for batch_idx, Data in enumerate(data_loader):

                    data = Data[v].cuda() if self.use_cuda else Data[v]
                    listout, latent_dist = self.model(data)
                    z = self.model._latest_z

                    loss_rec = F.binary_cross_entropy(
                        listout.view(-1, self.model.num_pixels),
                        data.view(-1, self.model.num_pixels)
                    ) * self.model.num_pixels
                    kl_loss = self._kl_normal_loss(latent_dist[0], latent_dist[1])
                    VAE_loss = loss_rec + kl_loss

                    nrcr_loss = torch.tensor(0.0, device=z.device)

                    self.optimizer.zero_grad()
                    VAE_loss.backward(retain_graph=True)

                    self.historical_latent_memory[v][batch_idx] = z.detach()

                    base_gradient_response = z.grad.clone()

                    nrcr_loss, latent_similarity, gradient_relations = compute_nrcr_loss(
                        z, base_gradient_response.detach(), self.rank)

                    if v == 0:
                        (self.alpha * nrcr_loss).backward()

                        self.historical_response_memory[v][batch_idx] = z.grad.detach()
                        self.optimizer.step()

                        ctgs_loss = torch.tensor(0.0, device=z.device)

                    else:

                        (self.alpha * nrcr_loss).backward(retain_graph=True)

                        self.historical_response_memory[v][batch_idx] = z.grad.detach()
                        current_optimization_response = z.grad.clone()

                        historical_latent_representations = []
                        for idx in range(v):
                            historical_z = self.historical_latent_memory[idx].get(batch_idx)
                            if historical_z is not None:
                                historical_latent_representations.append(historical_z)

                        fused_historical_representation = None
                        if len(historical_latent_representations) > 0:
                            lstm_input = torch.stack(historical_latent_representations, dim=1)
                            fused_historical_representation = self.model.process_sequence_with_lstm(lstm_input)

                        ctgs_loss = torch.tensor(0.0, device=z.device)

                        if fused_historical_representation is not None:

                            historical_optimization_responses = []
                            for idx in range(v):
                                historical_response = self.historical_response_memory[idx].get(batch_idx)
                                if historical_response is not None:
                                    historical_optimization_responses.append(historical_response)

                            if len(historical_optimization_responses) > 0:
                                historical_to_current_matrices = []
                                for historical_response in historical_optimization_responses:
                                    propagation_matrix = build_cross_temporal_gradient_propagation(current_optimization_response, historical_response)

                                    historical_to_current_matrices.append(propagation_matrix)

                                S_historical_to_current = torch.stack(historical_to_current_matrices).mean(dim=0)
                                S_historical_to_current = F.normalize(S_historical_to_current, p=1, dim=1)
                                current_from_history = torch.matmul(S_historical_to_current, fused_historical_representation)

                                current_synchronization_loss = F.l1_loss(F.normalize(current_from_history, p=2), F.normalize(z, p=2))

                                current_to_historical_matrices = []
                                for historical_response in historical_optimization_responses:
                                    propagation_matrix = build_cross_temporal_gradient_propagation(historical_response, current_optimization_response)

                                    current_to_historical_matrices.append(propagation_matrix)

                                S_current_to_historical = torch.stack(current_to_historical_matrices).mean(dim=0)
                                S_current_to_historical = F.normalize(S_current_to_historical, p=1, dim=1)
                                history_from_current = torch.matmul(S_current_to_historical, z)
                                historical_synchronization_loss = F.l1_loss(F.normalize(history_from_current, p=2), F.normalize(fused_historical_representation, p=2))

                                ctgs_loss = current_synchronization_loss + historical_synchronization_loss

                        (self.beta * ctgs_loss).backward()
                        self.optimizer.step()

                if (epoch + 1) % 10 == 0:
                    print(f'epoch: {epoch+1}, VAE loss: {VAE_loss.item():.4f}, '
                          f' KL loss: {kl_loss.item():.4f}, '
                          f' NRCR loss: {nrcr_loss.item():.4f}, '
                          f' CTGS loss: {ctgs_loss.item():.4f} ')

                if (epoch + 1) == epochs:
                    self.model.eval()
                    with torch.no_grad():
                        learned_features = []
                        y_true = []
                        for Data in evaluation_loader:
                            data = Data[v].cuda() if self.use_cuda else Data[v]
                            encodings = self.model.encode(data)
                            embedding = self.model.reparameterize(encodings)
                            learned_features.append(embedding)
                            y_true.append(Data[-1])

                        learned_features = torch.concat(learned_features, dim=0)
                        y_true = torch.concat(y_true, dim=0)
                        y_true = np.squeeze(y_true.detach().cpu().numpy())

                        y_pred, _ = self.model.clustering(learned_features, n_clusters, random_state=0)
                        acc, nmi, ari, pur, fscore, precision, recall, vmeasure = evaluate_clustering(
                            y_true, y_pred.cpu().numpy()
                        )
                        all_view_results[v] = {
                            "acc": acc,
                            "nmi": nmi,
                            "ari": ari,
                            "pur": pur,
                            "fscore": fscore,
                            "precision": precision,
                            "recall": recall,
                            "vmeasure": vmeasure
                        }

        return all_view_results
