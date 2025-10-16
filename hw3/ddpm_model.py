"""
DDPM (Denoising Diffusion Probabilistic Model) implementation for HW3.
Based on: https://arxiv.org/abs/2006.11239

Implements:
- Position embeddings for time steps
- 3-layer ResNet (MLP with residual connections)
- DDPM forward and reverse diffusion
"""
import torch
import torch.nn as nn
import numpy as np


class PositionalEmbedding(nn.Module):
    """
    Sinusoidal position embedding for time steps.
    Similar to Transformer positional encoding.
    """
    def __init__(self, dim, max_timesteps=1000):
        super().__init__()
        self.dim = dim

        # Create position encoding matrix
        position = torch.arange(max_timesteps).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() *
                            (-np.log(10000.0) / dim))

        pe = torch.zeros(max_timesteps, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, t):
        """
        Args:
            t: (batch_size,) timestep indices
        Returns:
            (batch_size, dim) position embeddings
        """
        return self.pe[t]


class ResidualBlock(nn.Module):
    """
    Residual block with ReLU activation.
    """
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.fc(x)


class SimpleResNet(nn.Module):
    """
    Simple 3-layer ResNet (MLP with residual connections) for score function.
    Takes data x and time embedding t_emb as input.
    """
    def __init__(self, data_dim, hidden_dim=128, time_emb_dim=64):
        super().__init__()
        self.data_dim = data_dim
        self.time_emb_dim = time_emb_dim

        # Input projection: concatenate x and t_emb
        input_dim = data_dim + time_emb_dim

        # Initial projection to hidden dimension
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 3 residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
        ])

        # Output projection back to data dimension
        self.output_proj = nn.Linear(hidden_dim, data_dim)

        self.relu = nn.ReLU()

    def forward(self, x, t_emb):
        """
        Args:
            x: (batch_size, data_dim) data samples
            t_emb: (batch_size, time_emb_dim) time embeddings
        Returns:
            (batch_size, data_dim) predicted noise
        """
        # Concatenate data and time embedding
        h = torch.cat([x, t_emb], dim=-1)

        # Project to hidden dimension
        h = self.relu(self.input_proj(h))

        # Apply residual blocks
        for res_block in self.res_blocks:
            h = self.relu(res_block(h))

        # Project to output
        return self.output_proj(h)


class DDPM(nn.Module):
    """
    Denoising Diffusion Probabilistic Model.
    Implements the training and sampling algorithms from the DDPM paper.
    """
    def __init__(self, data_dim, hidden_dim=128, time_emb_dim=64,
                 num_timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.data_dim = data_dim
        self.num_timesteps = num_timesteps

        # Position embedding for time steps
        self.time_embedding = PositionalEmbedding(time_emb_dim, num_timesteps)

        # Noise prediction network (epsilon_theta)
        self.epsilon_net = SimpleResNet(data_dim, hidden_dim, time_emb_dim)

        # Define beta schedule (linear)
        self.register_buffer('betas', torch.linspace(beta_start, beta_end, num_timesteps))

        # Pre-compute useful quantities
        alphas = 1.0 - self.betas
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0))
        self.register_buffer('alphas_cumprod_prev',
                            torch.cat([torch.ones(1), self.alphas_cumprod[:-1]]))

        # Calculations for diffusion q(x_t | x_{t-1})
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                            torch.sqrt(1.0 - self.alphas_cumprod))

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.register_buffer('posterior_variance',
                            self.betas * (1.0 - self.alphas_cumprod_prev) /
                            (1.0 - self.alphas_cumprod))

    def q_sample(self, x_0, t, noise=None):
        """
        Forward diffusion: sample x_t from q(x_t | x_0).
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

        Args:
            x_0: (batch_size, data_dim) original data
            t: (batch_size,) timestep indices
            noise: optional noise tensor
        Returns:
            x_t: noisy data at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Get coefficients for this timestep
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)

        # Sample x_t
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
        return x_t

    def p_losses(self, x_0, t, noise=None):
        """
        Compute the "simple" loss: E[||noise - epsilon_theta(x_t, t)||^2]

        Args:
            x_0: (batch_size, data_dim) original data
            t: (batch_size,) timestep indices
            noise: optional noise tensor
        Returns:
            loss: scalar loss
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Sample x_t
        x_t = self.q_sample(x_0, t, noise)

        # Get time embedding
        t_emb = self.time_embedding(t)

        # Predict noise
        predicted_noise = self.epsilon_net(x_t, t_emb)

        # Compute MSE loss
        loss = torch.nn.functional.mse_loss(predicted_noise, noise)
        return loss

    def forward(self, x):
        """
        Forward pass for training.
        Randomly sample timesteps and compute loss.

        Args:
            x: (batch_size, data_dim) data samples
        Returns:
            loss: scalar loss
        """
        batch_size = x.shape[0]

        # Randomly sample timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,),
                         device=x.device, dtype=torch.long)

        # Compute loss
        return self.p_losses(x, t)

    @torch.no_grad()
    def p_sample(self, x_t, t):
        """
        Reverse diffusion: sample x_{t-1} from p(x_{t-1} | x_t).

        Args:
            x_t: (batch_size, data_dim) noisy data at timestep t
            t: (batch_size,) timestep indices
        Returns:
            x_{t-1}: denoised data at timestep t-1
        """
        # Get time embedding
        t_emb = self.time_embedding(t)

        # Predict noise
        predicted_noise = self.epsilon_net(x_t, t_emb)

        # Get coefficients
        alpha = self.alphas[t].view(-1, 1)
        alpha_bar = self.alphas_cumprod[t].view(-1, 1)
        beta = self.betas[t].view(-1, 1)

        # Predict x_0
        predicted_x0 = (x_t - torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha_bar)

        # Compute mean of p(x_{t-1} | x_t, x_0)
        mean = (1 / torch.sqrt(alpha)) * (x_t - (beta / torch.sqrt(1 - alpha_bar)) * predicted_noise)

        if t[0] == 0:
            return mean
        else:
            # Add noise
            variance = self.posterior_variance[t].view(-1, 1)
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(variance) * noise

    @torch.no_grad()
    def sample(self, num_samples, device='cpu'):
        """
        Sample from the model using reverse diffusion.

        Args:
            num_samples: number of samples to generate
            device: device to generate samples on
        Returns:
            samples: (num_samples, data_dim) generated samples
        """
        # Start from pure noise
        x = torch.randn(num_samples, self.data_dim, device=device)

        # Reverse diffusion
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((num_samples,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch)

        return x


def create_ddpm_1d(hidden_dim=128, time_emb_dim=64, num_timesteps=1000):
    """Create DDPM model for 1D data"""
    return DDPM(data_dim=1, hidden_dim=hidden_dim, time_emb_dim=time_emb_dim,
                num_timesteps=num_timesteps)


def create_ddpm_2d(hidden_dim=256, time_emb_dim=64, num_timesteps=1000):
    """Create DDPM model for 2D data"""
    return DDPM(data_dim=2, hidden_dim=hidden_dim, time_emb_dim=time_emb_dim,
                num_timesteps=num_timesteps)
