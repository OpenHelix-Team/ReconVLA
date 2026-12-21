import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reconvla"))
from recon.model import ReconConfig, ReconQwen2ForCausalLM
from recon.model.multimodal_denoiser.denoiser_dit import ReconDenoiser
from recon.model.recon_arch import masked_vm_loss


def small_head(config):
    return ReconDenoiser(x_channel=4, z_channel=32, embed_dim=32, depth=1, n_patches=4)


class ReconstructionTests(unittest.TestCase):
    def test_mask(self):
        x = torch.tensor([1.0, 100.0, 3.0, 200.0] * 2, requires_grad=True)
        valid = torch.tensor([True, False])
        self.assertEqual(masked_vm_loss(x, ~torch.ones_like(valid)).item(), 0)
        loss = masked_vm_loss(x, valid)
        self.assertEqual(loss.item(), 2)
        loss.backward()
        self.assertEqual(x.grad.tolist(), [0.25, 0] * 4)

    def test_checkpoint_and_joint_loss(self):
        torch.manual_seed(0)
        config = ReconConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_mm_inv_proj=True,
            recon_enable=True,
            reconstruct_image_num=1,
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
            decode_image_size=4,
            reconstruct_image=False,
        )
        m = ReconQwen2ForCausalLM(config)
        m.model.mm_inv_projector = small_head(config)
        with torch.no_grad():
            m.model.mm_inv_projector.net.final_layer.linear.weight.fill_(0.05)
        with (
            tempfile.TemporaryDirectory() as d,
            patch("recon.model.language_model.recon_qwen.build_inv_projector", small_head),
        ):
            m.save_pretrained(d)
            restored, info = ReconQwen2ForCausalLM.from_pretrained(
                d, restore_reconstruction_head=True, output_loading_info=True
            )
            self.assertFalse(info["missing_keys"] or info["unexpected_keys"], info)
            for k, v in m.model.mm_inv_projector.state_dict().items():
                torch.testing.assert_close(v, restored.model.mm_inv_projector.state_dict()[k])
        restored.train()
        restored.model.image_embed_len = 4
        restored.model.pixel_decoder = NS(
            encode=lambda x: NS(latent_dist=NS(sample=lambda: x[:, :1])),
            shift_factor=0.0,
            scaling_factor=1.0,
        )
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        result = restored.inner_forward(
            input_ids=ids,
            labels=ids,
            target_images=torch.rand(1, 3, 4, 4),
            boi_ids=[1],
            eoi_ids=[4],
            use_cache=False,
        )
        torch.testing.assert_close(result.loss, result.lm_loss + result.vm_loss)
        result.loss.backward()
        for param in [
            restored.lm_head.weight,
            restored.model.mm_inv_projector.net.final_layer.linear.weight,
        ]:
            self.assertGreater(param.grad.abs().sum().item(), 0)
        restored.config.reconstruct_image = True
        with patch.object(restored, "compute_vm_loss", return_value=torch.tensor(1.0)):
            output = restored.inner_forward(input_ids=ids, labels=ids, use_cache=False)
            self.assertTrue(output.loss.requires_grad)
            torch.testing.assert_close(output.loss, output.lm_loss + 1)
