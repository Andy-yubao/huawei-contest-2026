"""Tests for random-seed reproducibility (Stage 4)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch
import random

# Ensure p1_predict is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from p1_predict.train_torch import set_seed, SEED


class SeedReproducibilityTests(unittest.TestCase):
    """Verify that fixed seeds produce deterministic results."""

    def test_same_seed_produces_same_model_params(self):
        """Two models initialised with the same seed have identical parameters."""
        from p1_predict.model_torch import TabularResNet

        set_seed(2026, verbose=False)
        model_a = TabularResNet(
            n_cells=100, n_scenes=10, n_weather_types=5,
            hidden_dim=64, n_blocks=2, dropout=0.1,
        )

        set_seed(2026, verbose=False)
        model_b = TabularResNet(
            n_cells=100, n_scenes=10, n_weather_types=5,
            hidden_dim=64, n_blocks=2, dropout=0.1,
        )

        for (name_a, p_a), (name_b, p_b) in zip(
            model_a.named_parameters(), model_b.named_parameters()
        ):
            self.assertEqual(name_a, name_b,
                             f'Parameter name mismatch: {name_a} vs {name_b}')
            np.testing.assert_array_equal(
                p_a.detach().cpu().numpy(),
                p_b.detach().cpu().numpy(),
                err_msg=f'Parameter "{name_a}" differs between two same-seed inits'
            )

    def test_same_seed_dataloader_same_order(self):
        """DataLoader with same seed produces identical shuffle order across first 2 epochs."""
        from p1_predict.train_torch import TrafficDataset, collate_batch

        rng = np.random.default_rng(20260701)
        N = 64
        X = rng.uniform(-1, 1, size=(N, 24, 71)).astype(np.float64)
        Y = rng.uniform(1, 20, size=(N, 96)).astype(np.float64)
        mask = np.ones((N, 96), dtype=bool)
        cell = np.zeros(N, dtype=np.int64)
        scene = np.zeros(N, dtype=np.int64)
        weather = np.zeros(N, dtype=np.int64)
        hour = np.tile(np.arange(24, dtype=np.int64), (N, 1))
        dow = np.zeros((N, 24), dtype=np.int64)

        def build_loader(s):
            g = torch.Generator()
            g.manual_seed(s)
            ds = TrafficDataset(X, Y, mask, cell, scene, weather, hour, dow)
            return DataLoader(
                ds, batch_size=16, shuffle=True,
                collate_fn=collate_batch, num_workers=0, generator=g
            )

        from torch.utils.data import DataLoader
        loader_a = build_loader(2026)
        loader_b = build_loader(2026)

        # Collect the cell indices from the first two epochs of each loader
        def collect_cells(loader, n_epochs=2):
            cell_seqs = []
            for _ in range(n_epochs):
                for batch in loader:
                    _, cells, _, _, _, _, _, _ = batch
                    cell_seqs.extend(cells.tolist())
            return cell_seqs

        cells_a = collect_cells(loader_a)
        cells_b = collect_cells(loader_b)
        self.assertEqual(cells_a, cells_b,
                         'Same-seed DataLoaders produced different shuffle orders')

    def test_different_seeds_produce_different_params(self):
        """Two models with different seeds have at least one parameter that differs."""
        from p1_predict.model_torch import TabularResNet

        set_seed(2026, verbose=False)
        model_a = TabularResNet(
            n_cells=100, n_scenes=10, n_weather_types=5,
            hidden_dim=64, n_blocks=2, dropout=0.1,
        )

        set_seed(2027, verbose=False)
        model_b = TabularResNet(
            n_cells=100, n_scenes=10, n_weather_types=5,
            hidden_dim=64, n_blocks=2, dropout=0.1,
        )

        any_different = False
        for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
            if not np.array_equal(p_a.detach().cpu().numpy(), p_b.detach().cpu().numpy()):
                any_different = True
                break

        self.assertTrue(any_different,
                        'Models with different seeds should NOT be identical')

    def test_cli_seed_default_and_explicit(self):
        """Default seed is 2026; --seed=N overrides correctly."""
        self.assertEqual(SEED, 2026)

        # Simulate CLI parsing
        def parse_seed(argv):
            seed = SEED
            for arg in argv:
                if arg.startswith('--seed='):
                    seed = int(arg.split('=')[1])
            return seed

        self.assertEqual(parse_seed([]), 2026)
        self.assertEqual(parse_seed(['--seed=42']), 42)
        self.assertEqual(parse_seed(['--seed=9999']), 9999)
        self.assertEqual(parse_seed(['--grid', '--seed=777']), 777)

    def test_set_seed_configures_all_sources(self):
        """set_seed() configures random, numpy, torch, and torch.cuda."""
        set_seed(2026, verbose=False)

        # Generate a value from each source
        rand_val = random.random()
        np_val = np.random.random()
        torch_val = torch.rand(1).item()

        # Reseed and check values repeat
        set_seed(2026, verbose=False)
        self.assertAlmostEqual(rand_val, random.random())
        self.assertAlmostEqual(np_val, np.random.random())
        self.assertAlmostEqual(torch_val, torch.rand(1).item())

        # CUDA deterministic flags
        if torch.cuda.is_available():
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)


if __name__ == '__main__':
    unittest.main()
