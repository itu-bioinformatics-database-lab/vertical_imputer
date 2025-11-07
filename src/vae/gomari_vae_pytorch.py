import torch
from torch import nn

# Utils
from src.utils.torch_utils import get_device


class EncoderVAE(torch.nn.Module):
    def __init__(self, n_features: int, n_intermediate: int):
        """
        Encoder module of the Gomari Metabolite Variational Autoencoder

        Keras LeakyReLU alpha: float = 0.3

        Parameters:
            - n_features: Input feature size, metabolite names as columns, eg. 217 in TwinsUK
            - n_intermediate: Intermediate dimension, eg. 200 in referance study
        """
        super(EncoderVAE, self).__init__()

        self.n_features = n_features
        self.n_intermediate = n_intermediate

        # Encoder module
        self.encoder = nn.Sequential(
            nn.Linear(in_features=self.n_features, out_features=self.n_intermediate),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),
        )

    def forward(self, x):
        return self.encoder(x)


class DecoderVAE(torch.nn.Module):
    def __init__(self, n_features: int, n_intermediate: int, n_latent: int):
        """
        Decoder module of the Gomari Metabolite Variational Autoencoder

        Keras LeakyReLU alpha: float = 0.3

        Parameters:
            - n_features: Input feature size, metabolite names as columns, eg. 217 in TwinsUK
            - n_intermediate: Intermediate dimension, eg. 200 in referance study
            - n_latent: Latent dimension to sample mu and sigma, eg. 18 in study
        """
        super(DecoderVAE, self).__init__()

        self.n_features = n_features
        self.n_intermediate = n_intermediate
        self.n_latent = n_latent

        # Decoder module
        self.decoder = nn.Sequential(
            nn.Linear(in_features=self.n_latent, out_features=self.n_intermediate),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),
            nn.Linear(in_features=self.n_intermediate, out_features=self.n_features),
        )

    def forward(self, x):
        return self.decoder(x)


class GomariVAE(torch.nn.Module):
    def __init__(
        self,
        n_features: int,
        n_intermediate: int,
        n_latent: int,
        kl_beta: float = 1e-2,
    ):
        """
        Variational Autoencoder (VAE) Model proposed in paper with PyTorch by Sadi Çelik:

        Variational autoencoders learn universal latent representations of metabolomics data
        Daniel P. Gomari, Annalise Schweickart, Leandro Cerchietti, Elisabeth Paietta,
        Hugo Fernandez, Hassen Al-Amin, Karsten Suhre, Jan Krumsiek

        Parameters:
            - n_features: Input feature size, metabolite names as columns, eg. 217 in TwinsUK
            - n_intermediate: Intermediate dimension, eg. 200 in referance study
            - n_latent: int = Latent dimension to sample mu and sigma, eg. 18 in study
            - kl_beta = Coefficient for KL divergence loss
        """
        super(GomariVAE, self).__init__()

        self.n_features = n_features
        self.n_intermediate = n_intermediate
        self.n_latent = n_latent

        self.kl_beta = kl_beta

        # VAE consists of encoder, latent space and a decoder part
        # Encoder block
        self.encoder = EncoderVAE(self.n_features, self.n_intermediate)

        # Fully connected layers for logvar and mu
        self.latent_mu = nn.Linear(
            in_features=self.n_intermediate, out_features=self.n_latent
        )
        self.latent_sigma = nn.Linear(
            in_features=self.n_intermediate, out_features=self.n_latent
        )

        # Decoder block
        self.decoder = DecoderVAE(self.n_features, self.n_intermediate, self.n_latent)

        self.device = self.__get_device()
        self.to(device=self.device)

    @staticmethod
    def __get_device():
        device = get_device()
        print(f"Training on {device}.")
        return device

    def forward(self, x):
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
        # PAPER: Sum in original Keras implementation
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
        recon_x = recon_x.to(self.device)
        x = x.to(self.device)
        mu = mu.to(self.device)
        logvar = logvar.to(self.device)

        loss = None

        # Reconstruction loss
        reconstruction_loss = self.reconstruction_loss_function(recon_x, x, mask)
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(
            1 + logvar - torch.square(mu) - torch.exp(logvar), dim=-1
        )
        # PAPER: Total loss = 50% rec + (50% KL divergence loss * self.kl_beta=1e-2)
        loss = torch.mean(reconstruction_loss + self.kl_beta * kl_loss)

        return loss
