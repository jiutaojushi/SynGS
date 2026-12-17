import torch
import torch.nn as nn
import torch.nn.functional as F


class LightMLP(nn.Module):
    def __init__(self, D=3, W=64, n_freqs=6, n_view_freqs=4, view_W=32):
        super().__init__()

        self.D = int(D)
        self.n_freqs = int(n_freqs)
        self.n_view_freqs = int(n_view_freqs)

        # === frequency bands ===
        self.register_buffer(
            'xyz_freq_bands',
            2.0 ** torch.linspace(0.0, self.n_freqs - 1, self.n_freqs)
        )
        self.register_buffer(
            'view_freq_bands',
            2.0 ** torch.linspace(0.0, self.n_view_freqs - 1, self.n_view_freqs)
        )

        # === input dims ===
        self.xyz_input_dim = 3 + 3 * 2 * self.n_freqs
        self.view_input_dim = 3 + 3 * 2 * self.n_view_freqs

        # === trunk with skip ===
        self.fc1 = nn.Linear(self.xyz_input_dim, W)
        self.fc2 = nn.Linear(W, W)
        self.fc3 = nn.Linear(W + self.xyz_input_dim, W)  # skip concat

        # === global branch ===
        # output: rgb_base (3) + opacity (1)
        self.output_layer_global = nn.Linear(W, 4)

        # === view branch ===
        self.view_mlp = nn.Sequential(
            nn.Linear(self.view_input_dim, view_W),
            nn.SiLU(inplace=False),
            nn.Linear(view_W, 2 * W),  # gamma + beta
        )

        # only predict RGB residual (opacity is view-independent)
        self.output_layer_view = nn.Linear(W, 3)

        # === zero initialization ===
        nn.init.zeros_(self.output_layer_global.weight)
        nn.init.zeros_(self.output_layer_global.bias)
        nn.init.zeros_(self.view_mlp[-1].weight)
        nn.init.zeros_(self.view_mlp[-1].bias)
        nn.init.zeros_(self.output_layer_view.weight)
        nn.init.zeros_(self.output_layer_view.bias)

    # === positional encoding (vectorized) ===
    def encode(self, x, freq_bands):
        """
        x: [N, 3]
        """
        x_exp = x[..., None] * freq_bands  # [N, 3, F]
        sin = torch.sin(x_exp)
        cos = torch.cos(x_exp)
        out = torch.cat([sin, cos], dim=-1)  # [N, 3, 2F]
        out = out.view(x.shape[0], -1)
        return torch.cat([x, out], dim=-1)

    def forward(self, x, viewdir=None):
        """
        x: [N, 3]
        viewdir: [N, 3]
        """

        # === encode xyz ===
        x_in = self.encode(x, self.xyz_freq_bands)

        # === trunk with skip ===
        h = F.silu(self.fc1(x_in))
        h = F.silu(self.fc2(h))
        h = torch.cat([h, x_in], dim=-1)  # skip
        feat = F.silu(self.fc3(h))

        # === global ===
        out_global = self.output_layer_global(feat)
        rgb_base = out_global[:, 0:3]
        opacity = out_global[:, 3:4]

        # === view-dependent ===
        if viewdir is not None and self.D == 6:
            v_in = self.encode(viewdir, self.view_freq_bands)
            gamma_beta = self.view_mlp(v_in)
            gamma, beta = torch.split(gamma_beta, feat.shape[-1], dim=-1)
            gamma = torch.tanh(gamma)  # limit modulation to [-1, 1]
            mod_feat = (1.0 + gamma) * feat + beta
            rgb_res = self.output_layer_view(mod_feat)
            rgb = rgb_base + rgb_res
        else:
            rgb = rgb_base

        # === smooth output via tanh ===
        delta_dc = 0.5 * torch.tanh(rgb)
        delta_opacity = 2.0 * torch.tanh(opacity)

        return delta_dc, delta_opacity
