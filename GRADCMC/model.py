import torch
from torch import nn
EPS = 1e-12
from torch_clustering.kmeans import PyTorchKMeans

class VAE(nn.Module):
    def __init__(self, img_size, z_variables=10, temperature=.67, view_num=2, hidden_dim=256, lstm_num_layers=3, lstm_dropout_rate=0.1, use_cuda=False):
        super(VAE, self).__init__()
        self.use_cuda = use_cuda

        self.img_size = img_size
        self.view_num = view_num
        self.temperature = temperature
        self.hidden_dim = hidden_dim
        self.reshape = (64, 3, 3)
        self.latent_dim = z_variables
        self.num_pixels = img_size[1] * img_size[2]

        self.lstm_num_layers = lstm_num_layers
        self.lstm_dropout_rate = lstm_dropout_rate
        self.gradient_lstm = nn.LSTM(
            input_size=self.latent_dim,
            hidden_size=self.latent_dim,
            num_layers=self.lstm_num_layers,
            batch_first=True,
            dropout=self.lstm_dropout_rate
        )

        self.Mv_img_to_features = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=0),
            nn.ReLU()
        )

        self.Mv_features_to_hidden = nn.Sequential(
            nn.Linear(64 * 5 * 5, hidden_dim),
            nn.ReLU()
        )

        self.means = nn.Linear(self.hidden_dim, self.latent_dim)
        self.log_vars = nn.Linear(self.hidden_dim, self.latent_dim)

        self.Mv_latent_to_features = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 64 * 5 * 5),
            nn.ReLU()
        )

        self.Mv_features_to_img = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 3, stride=1, padding=0),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def encode(self, X):

        batch_size = X.size()[0]
        feature = self.Mv_img_to_features(X)

        hidden = self.Mv_features_to_hidden(feature.view(batch_size, -1))

        latent_dist = [self.means(hidden), self.log_vars(hidden)]

        return latent_dist

    def reparameterize(self, latent_dist):

        mean, logvar = latent_dist
        samples = self.sample_normal(mean, logvar)
        return samples

    def sample_normal(self, mean, logvar):

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.zeros(std.size()).normal_()
            if self.use_cuda:
                eps = eps.cuda()
            return mean + std * eps
        else:

            return mean

    def decode(self, latent_samples):

        feature = self.Mv_latent_to_features(latent_samples)

        features_to_img = self.Mv_features_to_img(feature.view(-1, 64, 5, 5))

        return features_to_img

    def forward(self, X):
        latent_dist = self.encode(X)
        latent_sample = self.reparameterize(latent_dist)

        out_list = self.decode(latent_sample)
        self._latest_z = latent_sample

        self._latest_z.requires_grad_(True)

        self._latest_z.retain_grad()

        return out_list, latent_dist

    def clustering(self, features, num_clusters, random_state=None):
        kwargs = {
            'metric': 'cosine',
            'distributed': False,
            'random_state': random_state,
            'n_clusters': num_clusters,
            'verbose': False
        }

        clustering_model = PyTorchKMeans(
            init='k-means++',
            max_iter=10,
            tol=1e-4,
            **kwargs
        )

        psedo_labels = clustering_model.fit_predict(features.to(dtype=torch.float64))
        return psedo_labels, clustering_model.cluster_centers_

    def process_with_lstm(self, x, h0=None, c0=None):

        batch_size = x.size(0)

        x_seq = x.unsqueeze(1)

        if h0 is None:
            h0 = torch.zeros(self.gradient_lstm.num_layers, batch_size, self.latent_dim, device=x.device)
        if c0 is None:
            c0 = torch.zeros(self.gradient_lstm.num_layers, batch_size, self.latent_dim, device=x.device)

        lstm_out, _ = self.gradient_lstm(x_seq, (h0, c0))

        return lstm_out.squeeze(1)

    def process_sequence_with_lstm(self, x_seq):

        batch_size = x_seq.size(0)

        h0 = torch.zeros(self.gradient_lstm.num_layers, batch_size, self.latent_dim, device=x_seq.device)
        c0 = torch.zeros(self.gradient_lstm.num_layers, batch_size, self.latent_dim, device=x_seq.device)

        lstm_out, _ = self.gradient_lstm(x_seq, (h0, c0))
        return lstm_out[:, -1, :]
