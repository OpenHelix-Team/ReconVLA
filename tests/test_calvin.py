import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.calvin_metrics import load_questions, merge, question_ids, summarize
from reconvla.recon.calvin_views import compose_views


class CalvinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = {
            name: MagicMock()
            for name in (
                "calvin_agent",
                "calvin_agent.models.calvin_base_model",
                "calvin_agent.models.mcil",
                "calvin_agent.utils.utils",
                "calvin_env.envs.play_table_env",
                "cv2",
                "hydra",
                "omegaconf",
                "pyhash",
                "pytorch_lightning",
                "termcolor",
            )
        }
        modules["calvin_agent"].__path__ = [str(ROOT)]
        modules["calvin_agent.models.calvin_base_model"].CalvinBaseModel = object
        with patch.dict(sys.modules, modules):
            from evaluation import evaluate_policy_multiserver

            cls.policy = evaluate_policy_multiserver

    def test_chain_metrics(self):
        for lengths in ([0, 4], [0, 5] * 125, [0, 5] * 250, [0] * 5, [5] * 7):
            questions = [({}, list("abcde")) for _ in lengths]
            progress = MagicMock()
            progress.__iter__.return_value = iter(questions)
            with (
                tempfile.TemporaryDirectory() as directory,
                redirect_stdout(io.StringIO()),
                patch.object(self.policy, "tqdm", return_value=progress),
                patch.object(self.policy, "evaluate_sequence", side_effect=lengths),
            ):
                self.policy.evaluate_policy(None, None, 0, questions, 1, 0, "eval", directory)
                saved = json.loads(next((Path(directory) / "results").glob("*.json")).read_text())
            self.assertEqual(saved["sequence_lengths"], lengths)
            self.assertAlmostEqual(sum(saved["chain_sr"]), sum(lengths) / len(lengths))
            live = progress.set_description.call_args.args[0]
            for k in range(1, 6):
                rate = sum(x >= k for x in lengths) / len(lengths)
                self.assertEqual(saved["chain_sr"][k - 1], rate)
                self.assertIn(f"{k}/5 : {rate:.1%}", live)
        for x in ([], [0, 4, 2.0], [6], [-1], [True]):
            with self.assertRaises(ValueError):
                summarize(x)

    def test_steps(self):
        obs = dict(
            rgb_obs={"rgb_static": np.zeros(1), "rgb_gripper": np.zeros(1)}, robot_obs=np.zeros(15)
        )
        oracle = SimpleNamespace(get_task_info_for_set=lambda *args: [])
        response = SimpleNamespace(status_code=200, json=lambda: [0.0] * 35)
        for single, steps, calls, expected in [
            (False, 360, None, 360),
            (True, 360, None, 360),
            (False, 13, None, 13),
            (False, 13, 2, 10),
        ]:
            model = self.policy.CustomModel("http://localhost", single)
            env = MagicMock()
            env.get_obs.return_value = obs
            env.step.return_value = obs, None, None, {}
            with (
                patch.object(self.policy.requests, "post", return_value=response),
                patch.multiple(self.policy, MAX_ENV_STEPS=steps, EP_LEN=calls),
            ):
                self.assertFalse(
                    self.policy.rollout(
                        env,
                        model,
                        oracle,
                        "x",
                        {"x": ["test"]},
                        defaultdict(list),
                        False,
                        None,
                        0,
                        0,
                        None,
                    )
                )
            self.assertEqual(env.step.call_count, expected)
            self.assertEqual(len(env.step.call_args.args[0]), 7)

    def test_answer_order_and_weighting(self):
        questions = load_questions(ROOT / "evaluation/question.json", 0, 500)
        for n in (1, 2, 3, 7, 499, 500):
            chunks = [self.policy.get_chunk(questions, n, i) for i in range(n)]
            self.assertTrue(all(chunks))
            self.assertEqual([q for chunk in chunks for q in chunk], questions)
        chunks = [questions[:3], questions[3:5]]
        shards = [
            dict(
                num_chunks=2,
                chunk_idx=i,
                question_ids=question_ids(q),
                sequence_lengths=[i * 5] * len(q),
                protocol={"max_env_steps": 360},
            )
            for i, q in enumerate(chunks)
        ]
        self.assertEqual(merge(shards[::-1], questions[:5])["chain_sr"], [0.4] * 5)
        for bad in (shards[:1], shards[:1] * 2, [shards[0], dict(shards[1], protocol={})]):
            with self.assertRaises(ValueError):
                merge(bad, questions[:5])
        with self.assertRaises(ValueError):
            merge(shards, questions[1:6])

    def test_composition(self):
        image = compose_views(
            Image.new("RGB", (200, 200), "red"), Image.new("RGB", (84, 84), "blue")
        )
        self.assertEqual(image.size, (334, 334))
        self.assertEqual(image.getpixel((0, 172)), (255, 0, 0))
        self.assertEqual(image.getpixel((0, 173)), (0, 0, 255))

    def test_training_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "torchrun"
            launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            launcher.chmod(0o755)
            for split in ("ABC_D", "ABCD_D", "bad"):
                env = dict(
                    os.environ,
                    PATH=tmp + os.pathsep + os.environ["PATH"],
                    CALVIN_SPLIT=split,
                    CHECKPOINT_ROOT="/tmp/test checkpoints",
                    DATA_ROOT="/tmp/test data",
                )
                for stage in ("pretrain", "finetune"):
                    proc = subprocess.run(
                        ["bash", str(ROOT / "reconvla/scripts/train_vla" / f"{stage}.sh")],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if split == "bad":
                        self.assertNotEqual(proc.returncode, 0)
                        continue
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    args = proc.stdout.splitlines()
                    self.assertEqual(
                        args[args.index("--data_path") + 1],
                        f"/tmp/test data/task_{split}/training_r5.json",
                    )
                    out = f"/tmp/test checkpoints/{split}"
                    self.assertEqual(args[args.index("--output_dir") + 1], f"{out}/{stage}")
                    if stage == "finetune":
                        self.assertEqual(
                            args[args.index("--model_name_or_path") + 1], f"{out}/pretrain"
                        )
