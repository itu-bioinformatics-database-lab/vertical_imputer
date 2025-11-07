import torch
from torch import nn

# Utils
from src.utils.metrics import RMSELoss
from src.utils.torch_utils import get_device


class EncoderVAE(torch.nn.Module):
    def __init__(self, in_features: int):
        """
        Encoder module of the Metabolite Variational Autoencoder

        Parameters:
            - in_features (int): Initial feature size of the specific study, columns
        """
        super(EncoderVAE, self).__init__()

        self.in_features = in_features

        self.ENC_HIDDEN_1 = int(in_features / 2)
        self.ENC_HIDDEN_2 = int(self.ENC_HIDDEN_1 / 2)
        self.ENC_HIDDEN_3 = int(self.ENC_HIDDEN_2 / 2)

        # Encoder module
        self.encoder = nn.Sequential(
            nn.Linear(in_features=self.in_features, out_features=self.ENC_HIDDEN_1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(in_features=self.ENC_HIDDEN_1, out_features=self.ENC_HIDDEN_2),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(in_features=self.ENC_HIDDEN_2, out_features=self.ENC_HIDDEN_3),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class DecoderVAE(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        """
        Decoder module of the Metabolite Variational Autoencoder

        Parameters:
            - in_features (int): Input size, equals to the latent dimension size
            - out_features (int): Initial feature size of the specific study, columns
        """
        super(DecoderVAE, self).__init__()

        self.out_features = out_features

        self.DEC_HIDDEN_3 = int(out_features / 2)
        self.DEC_HIDDEN_2 = int(self.DEC_HIDDEN_3 / 2)
        self.DEC_HIDDEN_1 = int(self.DEC_HIDDEN_2 / 2)

        self.in_features = in_features

        # Decoder module
        self.decoder = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=self.DEC_HIDDEN_1),
            # TODO: nn.BatchNorm1d(num_features=self.DEC_HIDDEN_1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(in_features=self.DEC_HIDDEN_1, out_features=self.DEC_HIDDEN_2),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(in_features=self.DEC_HIDDEN_2, out_features=self.DEC_HIDDEN_3),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(in_features=self.DEC_HIDDEN_3, out_features=self.out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class MetaboliteBetaVAE(torch.nn.Module):

    num_iter = 0  # Global static variable to keep track of iterations

    def __init__(
        self,
        n_features: int,
        n_latent: int,
        loss_type: str = "B",
        kld_weight: float = 1e-2,
        beta: int = 4,
        gamma: float = 1000.0,
        max_capacity: int = 25,
        capacity_max_iter: int = 1e5,
    ):
        """
        Fully connected Metabolite ß-Variational Autoencoder (ß-VAE)

        Parameters:
            - n_features (int): Initial feature size of the specific study, columns.
            - n_latent (int): Latent dimension to sample mu and sigma.
            - loss_type (str): Different loss types for ß-VAE: 'B' or 'A'.
            - kld_weight (float): Weight for the KL divergence loss term (default: 1e-2).
            - beta (int): Beta parameter for controlling the disentanglement (default: 4).
            - gamma (float): Gamma parameter for controlling capacity C in the loss (default: 1000.0).
            - max_capacity (int): Maximum value for the capacity C in the loss (default: 25).
            - capacity_max_iter (int): Maximum number of iterations for adjusting capacity C (default: 1e5).
        """
        super(MetaboliteBetaVAE, self).__init__()

        self.n_features = n_features
        self.n_latent = n_latent
        self.loss_type = loss_type
        self.kld_weight = kld_weight
        self.beta = beta
        self.gamma = gamma
        self.C_max = torch.Tensor([max_capacity])
        self.C_stop_iter = capacity_max_iter

        # Encoder block
        self.encoder = EncoderVAE(in_features=self.n_features)

        # Fully connected layers for logvar and mu
        self.latent_mu = nn.Linear(
            in_features=int(self.n_features / 8), out_features=self.n_latent
        )
        self.latent_sigma = nn.Linear(
            in_features=int(self.n_features / 8), out_features=self.n_latent
        )

        # Decoder block
        self.decoder = DecoderVAE(
            in_features=self.n_latent, out_features=self.n_features
        )

        self.device = self.__get_device()
        self.to(device=self.device)

    @staticmethod
    def __get_device():
        device = get_device()
        print(f"PyTorch: Training model on device {device}.")
        return device

    def forward(self, x: torch.Tensor):
        x = x.to(self.device)
        mu = None
        logvar = None

        # Encoder block
        x = self.encoder(x)
        # Update mu and logvar
        mu = self.latent_mu(x)
        logvar = self.latent_sigma(x)
        # Reparameterize
        x = self.reparameterize(mu=mu, logvar=logvar)

        # Decoder block
        x = self.decoder(x)

        return x, mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from N(0,1).

        Parameters:
        - mu (torch.Tensor): Mean of the latent Gaussian [B x D]
        - logvar (torch.Tensor): Logarithm of the variance of the latent Gaussian [B x D]

        Returns:
        - out (torch.Tensor): Sampled tensor using reparameterization trick [B x D]
        """
        out = None

        std = torch.exp(0.5 * logvar)
        eps = torch.rand_like(std)
        out = torch.add(torch.multiply(eps, std), mu)

        return out

    def reconstruction_loss_function(
        self, recon_x: torch.Tensor, x: torch.Tensor, mask=None
    ) -> torch.Tensor:
        if mask is not None:
            recon_x = recon_x * mask
            x = x * mask
        # Reconstruction loss
        reconstruction_loss = nn.MSELoss(reduction="mean")(recon_x, x) * self.n_features
        # reconstruction_loss = nn.MSELoss(reduction="mean")(recon_x, x)  # MSE
        # reconstruction_loss = nn.L1Loss(reduction="mean")(recon_x, x)  # MAE
        # reconstruction_loss = RMSELoss(recon_x, x)  # RMSE
        return reconstruction_loss

    def loss_function(
        self,
        recon_x: torch.Tensor,
        x: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        mask=None,
    ):
        self.num_iter += 1

        recon_x = recon_x.to(self.device)
        x = x.to(self.device)
        mu = mu.to(self.device)
        logvar = logvar.to(self.device)

        loss = None

        # Reconstruction loss
        reconstruction_loss = self.reconstruction_loss_function(recon_x, x, mask)

        # KL divergence loss
        # kl_loss = torch.mean(
        #     -0.5 * torch.sum(1 + logvar - torch.square(mu) - torch.exp(logvar), dim=1),
        #     dim=0,
        # )
        kl_loss = -0.5 * torch.sum(
            1 + logvar - torch.square(mu) - torch.exp(logvar), dim=-1
        )

        # Total loss = Reconstruction loss + KL loss
        # loss = reconstruction_loss + self.kld_weight * kl_loss
        if self.loss_type == "B":  # https://openreview.net/forum?id=Sy2fzU9gl
            loss = torch.mean(
                reconstruction_loss + self.beta * self.kld_weight * kl_loss
            )
        elif self.loss_type == "A":  # https://arxiv.org/abs/1804.03599
            self.C_max = self.C_max.to(self.device)
            C = torch.clamp(
                self.C_max / self.C_stop_iter * self.num_iter, 0, self.C_max.data[0]
            )

            loss = torch.mean(
                reconstruction_loss + self.gamma * self.kld_weight * (kl_loss - C).abs()
            )
        else:
            raise ValueError("Undefined loss type.")

        return loss
