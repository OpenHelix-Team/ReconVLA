import base64
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import transformers as hf
from diffusers import AutoencoderKL
from PIL import Image
from safetensors.torch import load_file
from transformers.models.qwen2.tokenization_qwen2 import bytes_to_unicode

ROOT = Path(__file__).resolve().parents[1] / "reconvla"
sys.path.insert(0, str(ROOT))
import pre_train_vla_action as pt
import train_vla as ft
from recon.action_tokenizer import ActionTokenizer
from recon.model.multimodal_denoiser.denoiser_dit import ReconDenoiser
from serve.flask_server import LLMRobotServer, create_app


def small_head(config):
    return ReconDenoiser(x_channel=4, z_channel=32, embed_dim=32, depth=1, n_patches=4)


def make_tokenizer(root):
    if os.environ.get("QWEN2_TOKENIZER"):
        return hf.Qwen2Tokenizer.from_pretrained(os.environ["QWEN2_TOKENIZER"], local_files_only=True)
    (root / "vocab.json").write_text(json.dumps({v: k for k, v in bytes_to_unicode().items()}))
    (root / "merges.txt").write_text("#version: 0.2\n")
    return hf.Qwen2Tokenizer(
        str(root / "vocab.json"),
        str(root / "merges.txt"),
        additional_special_tokens=["<|im_end|>"],
        model_max_length=2048,
    )


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.d = Path(tmp.name)
        self.t = make_tokenizer(d)
        self.img = Image.new("RGB", (16, 16), "red")
        self.img.save(d / "test.png")
        raw = base64.b64encode((d / "test.png").read_bytes()).decode()
        for name in ["calvin", "bridge", "libero"]:
            c = name == "calvin"
            img = "test.png" if c else raw
            record = dict(
                id=name + "_0",
                embody=c,
                image=img,
                image_target=img,
                conversations=[
                    {
                        "from": "human",
                        "value": "move a\n<image>\nmove a" + ("\n" + " ".join(["0"] * 15) if c else ""),
                    },
                    {"from": "gpt", "value": " ".join(["0"] * (35 if c else 7))},
                ],
            )
            (d / name).write_text(json.dumps([record]))
        self.processor = hf.SiglipImageProcessor(size={"height": 16, "width": 16})
        self.stats = str(ROOT / "statistics.yaml")

    def dataset(self, mod):
        data = mod.DataArguments(
            image_folder=str(self.d), target_image_folder=str(self.d), action_stat=self.stats
        )
        data.image_processor = self.processor
        data.mm_use_im_start_end = False
        data.is_multimodal = True
        sources = [str(self.d / name) for name in ("calvin", "bridge", "libero")]
        return mod.LazySupervisedDataset(
            sources if mod is pt else sources[0], self.t, ActionTokenizer(self.t), data
        )

    def test_alignment(self):
        dataset = self.dataset(pt)
        self.assertEqual(len(dataset), 3)
        for i, row in enumerate(dataset.list_data_dict):
            batch = dataset[i]
            self.assertEqual(batch["input_ids"].eq(-200).sum().item(), 1)
            supervised = batch["labels"][batch["labels"] != -100]
            self.assertEqual(len(supervised), 36 if row["embody"] else 8)
            self.assertEqual(supervised[-1], self.t.convert_tokens_to_ids("<|im_end|>"))
            if row["embody"]:
                torch.testing.assert_close(batch["input_ids"], self.dataset(ft)[0]["input_ids"])
        dataset.list_data_dict[0]["image_target"] = None
        with self.assertRaises(ValueError):
            dataset[0]

    def test_calvin_directory(self):
        import numpy as np
        import yaml
        from scripts.helper.calvin_json import build_json_lang

        d = self.d
        raw = d / "task_ABC_D"
        (raw / "training").mkdir(parents=True)
        np.savez(
            raw / "training" / "episode_0000000.npz",
            rgb_static=np.zeros((20, 20, 3), dtype="uint8"),
            rgb_gripper=np.zeros((8, 8, 3), dtype="uint8"),
            robot_obs=np.zeros(15),
            rel_actions=np.zeros(7),
        )
        step = d / "crop_root" / "training" / "0_move"
        (step / "crop").mkdir(parents=True)
        (step / "lang_ann").mkdir()
        (step / "lang_ann" / "lang_ann.yaml").write_text(
            yaml.safe_dump(dict(ann="move", task="move", indx=[0, 0]))
        )
        self.img.save(step / "crop" / "frame_0000000.png")
        build_json_lang(raw, os.path.relpath(d / "crop_root"), d / "images", d / "out", 5, False)
        row = json.loads((d / "out" / "training_r5.json").read_text())[0]
        self.assertEqual(len(row["conversations"][1]["value"].split()), 35)
        self.assertTrue((d / "images" / raw.name / "vla_processed_r5" / row["image_target"]).is_file())

    def test_bfloat16(self):
        head = small_head(None).bfloat16()
        loss = head(torch.randn(2, 32, 2, 2), torch.randn(2, 4, 2, 2)).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(head.net.final_layer.linear.weight.grad)

    def test_pretrain_finetune_serve(self):
        d, t = self.d, self.t
        t.save_pretrained(d / "lm")
        hf.Qwen2ForCausalLM(
            hf.Qwen2Config(
                vocab_size=len(t),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                eos_token_id=t.eos_token_id,
                pad_token_id=t.pad_token_id,
            )
        ).save_pretrained(d / "lm")
        hf.SiglipVisionModel(
            hf.SiglipVisionConfig(
                image_size=16,
                patch_size=8,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
            )
        ).save_pretrained(d / "siglip")
        self.processor.save_pretrained(d / "siglip")
        AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(8, 8, 8, 8),
            latent_channels=1,
            norm_num_groups=4,
            scaling_factor=1.0,
            shift_factor=0.0,
        ).save_pretrained(d / "vae")
        for mod, src, dst in [(pt, "lm", "pre"), (ft, "pre", "fine")]:
            argv = [
                "train",
                "--output_dir",
                str(d / dst),
                "--model_name_or_path",
                str(d / src),
                "--vision_tower",
                str(d / "siglip"),
                "--mm_pixel_decoder",
                str(d / "vae"),
                "--version",
                "qwen_2",
                "--mm_projector_type",
                "mlp2x_gelu",
                "--mm_inv_projector_type",
                "denoiser_vit3x",
                "--action_stat",
                self.stats,
                "--image_folder",
                str(d),
                "--target_image_folder",
                str(d),
                "--mm_use_im_patch_token",
                "False",
                "--max_steps",
                "1",
                "--per_device_train_batch_size",
                "3",
                "--report_to",
                "none",
                "--save_strategy",
                "epoch",
                "--logging_steps",
                "1",
                "--use_cpu",
                "True",
                "--group_by_modality_length",
                "True",
                "--disable_tqdm",
                "True",
                "--image_aspect_ratio",
                "pad",
                "--data_path",
                str(d / "calvin"),
            ]
            if mod is pt:
                argv.extend(
                    [
                        str(d / "bridge"),
                        str(d / "libero"),
                        "--data_proportions",
                        "1",
                        "1",
                        "1",
                        "--unfreeze_mm_vision_tower",
                        "True",
                    ]
                )
            with (
                patch.object(sys, "argv", argv),
                patch("recon.model.recon_arch.build_inv_projector", small_head),
                patch("recon.model.language_model.recon_qwen.build_inv_projector", small_head),
                redirect_stdout(io.StringIO()),
            ):
                mod.train()
            history = json.loads((d / dst / "trainer_state.json").read_text())["log_history"]
            self.assertTrue(
                any(row.get("vm_loss", 0) > 0 and row.get("lm_loss", 0) > 0 for row in history)
            )
        policy = LLMRobotServer(
            NS(
                model_path=str(d / "fine"),
                model_base=None,
                device="cpu",
                temperature=0,
                top_p=None,
                num_beams=1,
                max_new_tokens=35,
                action_stat=self.stats,
                double_instruction=True,
            )
        )
        key = "model.vision_tower.vision_tower.vision_model.embeddings.patch_embedding.weight"
        before = load_file(d / "siglip" / "model.safetensors")[
            key.split("vision_tower.vision_tower.")[1]
        ]
        learned = load_file(d / "pre" / "model.safetensors")[key]
        self.assertFalse(torch.equal(before, learned))
        torch.testing.assert_close(policy.llm_robot.state_dict()[key], learned, rtol=0, atol=0)
        ids, images = policy.compose_robot_input(self.img, self.img, "move a", [0] * 15)
        train = self.dataset(ft)[0]
        torch.testing.assert_close(ids[0], train["input_ids"][:-36])
        with torch.inference_mode():
            out = policy.llm_robot.generate(
                ids,
                images=images,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=3,
                min_new_tokens=3,
            )
        self.assertEqual(tuple(out.shape), (1, 3))
        client = create_app(policy).test_client()

        def post(tokens):
            with patch.object(policy.llm_robot, "generate", return_value=tokens):
                return client.post(
                    "/predict",
                    data={
                        "json": (
                            io.BytesIO(
                                json.dumps({"instruction": "move a", "robot_obs": [0] * 15}).encode()
                            ),
                            "payload.json",
                        ),
                        "img_static": (io.BytesIO(bytes(200 * 200 * 3)), "s"),
                        "img_gripper": (io.BytesIO(bytes(84 * 84 * 3)), "g"),
                    },
                )

        response = post(train["labels"][-36:-1][None])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json), 35)
        self.assertEqual(post(torch.full((1, 35), t.eos_token_id)).status_code, 422)
