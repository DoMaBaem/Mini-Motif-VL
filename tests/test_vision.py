import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.vision import RMSNorm, Rotary2D, VisionAttention, VisionClassifier, tile_windows, untile_windows
from training.config import TrainingConfig, VisionConfig, load_config
from training.environment import inspect_environment
from training.vision import checkpoint, learning_rate, optimizer_for


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    def test_approved_config_and_schedule(self):
        path = Path("configs/vision/b0.yaml")
        config = load_config(path)
        self.assertEqual(config.model.patch_tokens, 196)
        self.assertEqual(config.seed, 42)
        schedule = [learning_rate(step, 18_750, config.training) for step in (1, 938, 18_750)]
        self.assertLess(schedule[0], schedule[1])
        self.assertEqual(schedule[1], config.training.peak_lr)
        self.assertAlmostEqual(schedule[2], config.training.min_lr)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text(path.read_text(encoding="utf-8").replace("microbatch: 16", "microbatch: 8"),
                           encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad)

    def test_rope_rows_and_columns_rotate_separate_halves(self):
        rope = Rotary2D(14, 64, 10_000)
        cos, sin = rope(torch.device("cpu"))
        basis = torch.zeros(1, 1, 196, 64)
        basis[..., 0] = basis[..., 32] = 1
        rotated = rope.rotate(basis, cos, sin)
        torch.testing.assert_close(rotated[..., 0, :], basis[..., 0, :])
        torch.testing.assert_close(rotated[..., 1, :32], basis[..., 1, :32])
        torch.testing.assert_close(rotated[..., 14, 32:], basis[..., 14, 32:])
        self.assertAlmostEqual(rotated[0, 0, 1, 33].item(), torch.sin(torch.tensor(1.)).item())
        self.assertAlmostEqual(rotated[0, 0, 14, 1].item(), torch.sin(torch.tensor(1.)).item())
        torch.testing.assert_close(rotated.norm(dim=-1), basis.norm(dim=-1))

    def test_exact_spatial_tiles_and_reverse(self):
        indices = torch.arange(196).reshape(1, 1, 196, 1)
        windows = tile_windows(indices, 14, 7)
        self.assertEqual(windows.shape, (4, 1, 49, 1))
        for tile, (row, col) in enumerate(((0, 0), (0, 7), (7, 0), (7, 7))):
            expected = [r * 14 + c for r in range(row, row + 7) for c in range(col, col + 7)]
            self.assertEqual(windows[tile, 0, :, 0].tolist(), expected)
        torch.testing.assert_close(untile_windows(windows, 14, 7), indices)

    def test_tiled_attention_matches_explicit_bidirectional_mask(self):
        cfg = VisionConfig()
        x = torch.randn(1, cfg.patch_tokens, cfg.dim, generator=torch.Generator().manual_seed(123))
        cos, sin = Rotary2D(cfg.grid, cfg.head_dim, cfg.rope_theta)(x.device)
        index = torch.arange(cfg.patch_tokens)
        tile_ids = 2 * (index // cfg.grid // 7) + (index % cfg.grid // 7)
        allowed = tile_ids[:, None] == tile_ids
        for layer in (0, 3):
            attention = VisionAttention(cfg, layer, 42)
            q = Rotary2D.rotate(attention.q_norm(attention.to_heads(attention.q(x))), cos, sin)
            k = Rotary2D.rotate(attention.k_norm(attention.to_heads(attention.k(x))), cos, sin)
            v = attention.to_heads(attention.v(x))
            logits = (q @ k.transpose(-1, -2)) / cfg.head_dim**0.5
            if layer == 0:
                logits = logits.masked_fill(~allowed, float("-inf"))
            result = (logits.softmax(-1) @ v).transpose(1, 2).flatten(-2)
            with sdpa_kernel(SDPBackend.MATH):
                torch.testing.assert_close(attention(x, cos, sin), attention.out(result), atol=2e-6, rtol=2e-5)

    def test_shared_initialization_and_checkpointed_backward(self):
        cfg = VisionConfig()
        checked = VisionClassifier(cfg, 42, True)
        direct = VisionClassifier(cfg, 42, False)
        self.assertEqual(sum(p.numel() for p in checked.parameters()), 14_496_740)
        self.assertEqual([block.attention.window for block in checked.encoder.blocks],
                         [7, 7, 7, None, 7, 7, 7, None])
        for a, b in zip(checked.parameters(), direct.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertLessEqual(checked.encoder.blocks[0].attention.q.weight.abs().max().item(), 0.06)
        self.assertTrue(torch.all(checked.encoder.blocks[0].attn_norm.weight == 1).item())
        images = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(123))
        with torch.no_grad():
            self.assertEqual(checked.encoder(images).shape, (1, 196, 384))
        with sdpa_kernel(SDPBackend.MATH):
            results = [model(images) for model in (checked, direct)]
            for logits in results:
                self.assertEqual(logits.shape, (1, 100))
                loss = F.cross_entropy(logits, torch.tensor([23]))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
        torch.testing.assert_close(*results)
        for a, b in zip(checked.parameters(), direct.parameters()):
            self.assertIsNotNone(a.grad)
            self.assertTrue(torch.isfinite(a.grad).all().item())
            self.assertGreater(a.grad.abs().max().item(), 0)
            torch.testing.assert_close(a.grad, b.grad)

    def test_bf16_norm_is_finite_and_matches_fp32(self):
        layer = RMSNorm(64, 1e-6)
        values = (torch.linspace(-10_000, 10_000, 64)[None]).bfloat16().requires_grad_()
        output = layer(values)
        output.float().sum().backward()
        self.assertTrue(torch.isfinite(values.grad).all().item())
        torch.testing.assert_close(output, layer(values.detach().float()).bfloat16())

    def test_atomic_checkpoint_preserves_optimizer_and_rng(self):
        model = torch.nn.Linear(3, 2)
        optimizer = optimizer_for(model, TrainingConfig())
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        rng = torch.random.get_rng_state()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.pt"
            checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng})
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            with self.assertRaises(FileExistsError):
                checkpoint(path, {})
            saved = torch.load(path, weights_only=True)
            fresh = torch.nn.Linear(3, 2)
            fresh_opt = optimizer_for(fresh, TrainingConfig())
            fresh.load_state_dict(saved["model"])
            fresh_opt.load_state_dict(saved["optimizer"])
            self.assertEqual([g["weight_decay"] for g in fresh_opt.param_groups], [0.05, 0.0])
            torch.testing.assert_close(saved["rng"], rng)
            for current, restored in zip(model.parameters(), fresh.parameters()):
                torch.testing.assert_close(restored, current)
                torch.testing.assert_close(optimizer.state[current]["exp_avg"], fresh_opt.state[restored]["exp_avg"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_cuda_bf16_backend_and_model_backward(self):
        config = load_config(Path("configs/vision/b0.yaml"))
        env = inspect_environment(config, 0)
        self.assertTrue(env["ready_for_b0"], env)
        model = VisionClassifier(config.model, config.seed, True).cuda()
        device = torch.device("cuda")
        inputs = torch.zeros(1, 3, 224, 224, device=device)
        with sdpa_kernel(getattr(SDPBackend, env["selected_backend"])), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long))
        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters()))
