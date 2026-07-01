"""PyTorch TabularResNet — Deep MLP with residual blocks and nn.Embedding layers.

Architecture:
  Per-hour embedding concat → flatten 24h → Input Proj → ResBlock×N → Output

Shape trace:
  cont [B, 24, 71] + cat_indices → per-hour feat [B, 24, 105]
  → flatten [B, 2520] → proj [B, H] → blocks [B, H] → output [B, 96]
"""

import numpy as np
import torch
import torch.nn as nn
import os


# ============================================================================
# Residual Block
# ============================================================================
class ResidualBlock(nn.Module):
    """Linear → LayerNorm → ReLU → Dropout → Linear → LayerNorm → +input → ReLU."""

    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.ln1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.ln2(out)
        out = out + residual
        return self.relu(out)


# ============================================================================
# Tabular ResNet
# ============================================================================
class TabularResNet(nn.Module):
    """Deep tabular model with entity embeddings and residual connections.

    Parameters:
      n_cells, n_scenes, n_weather_types: vocabulary sizes for embeddings
      cont_dim: continuous features per hour (default 71)
      n_hours: prediction horizon (default 24)
      hidden_dim: internal representation dimension
      n_blocks: number of ResidualBlocks
      dropout: dropout rate
      output_dim: 24h × 4 KPI = 96
    """

    def __init__(self,
                 n_cells=737, n_scenes=27, n_weather_types=4,
                 cell_emb_dim=16, scene_emb_dim=8, weather_emb_dim=2,
                 hour_emb_dim=4, dow_emb_dim=4,
                 cont_dim=71, n_hours=24,
                 hidden_dim=256, n_blocks=3, dropout=0.2,
                 output_dim=96):
        super().__init__()

        # Embedding layers
        self.emb_cell = nn.Embedding(n_cells, cell_emb_dim, padding_idx=0)
        self.emb_scene = nn.Embedding(n_scenes, scene_emb_dim, padding_idx=0)
        self.emb_weather = nn.Embedding(n_weather_types, weather_emb_dim, padding_idx=0)
        self.emb_hour = nn.Embedding(24, hour_emb_dim)
        self.emb_dow = nn.Embedding(7, dow_emb_dim)

        # Architecture dimensions
        self.cont_dim = cont_dim
        self.n_hours = n_hours
        self.emb_dim = cell_emb_dim + scene_emb_dim + weather_emb_dim + hour_emb_dim + dow_emb_dim
        self.per_hour_dim = cont_dim + self.emb_dim    # 71 + 34 = 105
        self.input_dim = n_hours * self.per_hour_dim    # 24 * 105 = 2520
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_fc = nn.Linear(self.input_dim, hidden_dim)
        self.input_ln = nn.LayerNorm(hidden_dim)
        self.input_relu = nn.ReLU()

        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)
        ])

        # Output projection
        self.output_fc = nn.Linear(hidden_dim, output_dim)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            # Zero out padding index
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, cont, cat_indices):
        """
        Args:
          cont: [B, n_hours, cont_dim] continuous features
          cat_indices: dict with keys:
            'cell_idx': [B] long tensor
            'scene_idx': [B] long tensor
            'weather_idx': [B] long tensor
            'hour_idx': [B, n_hours] long tensor
            'dow_idx': [B, n_hours] long tensor
        Returns: [B, output_dim]
        """
        B = cont.shape[0]

        # Embedding lookups (cell/scene/weather are per-sample, same across hours)
        cell_emb = self.emb_cell(cat_indices['cell_idx'])     # [B, 16]
        scene_emb = self.emb_scene(cat_indices['scene_idx'])  # [B, 8]
        weather_emb = self.emb_weather(cat_indices['weather_idx'])  # [B, 2]

        # Hour and dow embeddings are per-hour
        hour_emb = self.emb_hour(cat_indices['hour_idx'])     # [B, 24, 4]
        dow_emb = self.emb_dow(cat_indices['dow_idx'])        # [B, 24, 4]

        # Expand per-sample embeddings to each hour
        cell_emb_exp = cell_emb.unsqueeze(1).expand(-1, self.n_hours, -1)    # [B, 24, 16]
        scene_emb_exp = scene_emb.unsqueeze(1).expand(-1, self.n_hours, -1)  # [B, 24, 8]
        weather_emb_exp = weather_emb.unsqueeze(1).expand(-1, self.n_hours, -1)  # [B, 24, 2]

        # Concatenate per-hour: cont + all embeddings
        per_hour = torch.cat([
            cont,               # [B, 24, 71]
            cell_emb_exp,       # [B, 24, 16]
            scene_emb_exp,      # [B, 24, 8]
            weather_emb_exp,    # [B, 24, 2]
            hour_emb,           # [B, 24, 4]
            dow_emb,            # [B, 24, 4]
        ], dim=-1)  # [B, 24, 105]

        # Flatten: [B, 2520]
        x = per_hour.reshape(B, -1)

        # Input projection
        x = self.input_fc(x)
        x = self.input_ln(x)
        x = self.input_relu(x)

        # Residual blocks
        for block in self.blocks:
            x = block(x)

        # Output
        return self.output_fc(x)  # [B, 96]

    def count_parameters(self):
        """Return dict of parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}


# ============================================================================
# Weight export to .npy for NumPy inference
# ============================================================================
def export_weights(model, output_dir, cont_scaler, target_scaler):
    """Export all model weights and scalers as .npy files.

    Produces files for NumPy TabularResNetNumpy.load().

    Args:
      model: trained TabularResNet
      output_dir: directory to save .npy files
      cont_scaler: StandardScaler for continuous features [1, 71]
      target_scaler: StandardScaler for targets [1, 96]
    """
    os.makedirs(output_dir, exist_ok=True)
    sd = model.state_dict()

    # Embedding weights
    np.save(os.path.join(output_dir, 'emb_cell.npy'),
            sd['emb_cell.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'emb_scene.npy'),
            sd['emb_scene.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'emb_weather.npy'),
            sd['emb_weather.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'emb_hour.npy'),
            sd['emb_hour.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'emb_dow.npy'),
            sd['emb_dow.weight'].cpu().numpy())

    # Input projection
    np.save(os.path.join(output_dir, 'input_W.npy'),
            sd['input_fc.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'input_b.npy'),
            sd['input_fc.bias'].cpu().numpy())
    np.save(os.path.join(output_dir, 'input_ln_gamma.npy'),
            sd['input_ln.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'input_ln_beta.npy'),
            sd['input_ln.bias'].cpu().numpy())

    # Residual blocks
    n_blocks = len(model.blocks)
    for i in range(n_blocks):
        prefix = f'blocks.{i}'
        block = model.blocks[i]

        np.save(os.path.join(output_dir, f'block{i}_fc1_W.npy'),
                sd[f'{prefix}.fc1.weight'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_fc1_b.npy'),
                sd[f'{prefix}.fc1.bias'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_ln1_gamma.npy'),
                sd[f'{prefix}.ln1.weight'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_ln1_beta.npy'),
                sd[f'{prefix}.ln1.bias'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_fc2_W.npy'),
                sd[f'{prefix}.fc2.weight'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_fc2_b.npy'),
                sd[f'{prefix}.fc2.bias'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_ln2_gamma.npy'),
                sd[f'{prefix}.ln2.weight'].cpu().numpy())
        np.save(os.path.join(output_dir, f'block{i}_ln2_beta.npy'),
                sd[f'{prefix}.ln2.bias'].cpu().numpy())

    # Output projection
    np.save(os.path.join(output_dir, 'output_W.npy'),
            sd['output_fc.weight'].cpu().numpy())
    np.save(os.path.join(output_dir, 'output_b.npy'),
            sd['output_fc.bias'].cpu().numpy())

    # Model architecture metadata (for NumPy inference to know n_blocks, hidden_dim, etc.)
    import json
    meta = {
        'n_blocks': n_blocks,
        'hidden_dim': model.hidden_dim,
        'cont_dim': model.cont_dim,
        'n_hours': model.n_hours,
        'per_hour_dim': model.per_hour_dim,
        'input_dim': model.input_dim,
        'output_dim': 96,
        'emb_dims': {
            'cell': model.emb_cell.weight.shape[1],
            'scene': model.emb_scene.weight.shape[1],
            'weather': model.emb_weather.weight.shape[1],
            'hour': model.emb_hour.weight.shape[1],
            'dow': model.emb_dow.weight.shape[1],
        }
    }
    with open(os.path.join(output_dir, 'model_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    # Scalers
    cont_scaler.save(
        os.path.join(output_dir, 'scaler_cont_mu.npy'),
        os.path.join(output_dir, 'scaler_cont_sigma.npy'),
    )
    target_scaler.save(
        os.path.join(output_dir, 'target_mu.npy'),
        os.path.join(output_dir, 'target_sigma.npy'),
    )

    # Saving n_blocks as a separate file for easy loading
    np.save(os.path.join(output_dir, 'n_blocks.npy'),
            np.array(n_blocks, dtype=np.int64))

    print(f"[export] {2 + n_blocks * 8 + 5 + 2} weight files written to {output_dir}")
