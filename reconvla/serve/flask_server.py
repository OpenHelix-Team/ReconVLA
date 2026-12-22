import argparse
import json
import os

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image
from recon.action_tokenizer import ActionTokenizer
from recon.calvin_views import compose_views
from recon.mm_utils import get_model_name_from_path
from recon.model.builder import load_pretrained_model
from recon.vla_tokens import prompt_ids


class LLMRobotServer:
    def __init__(self, args):
        model_path = os.path.expanduser(args.model_path)
        model_name = get_model_name_from_path(model_path)
        model_base = args.model_base
        self.tokenizer, self.llm_robot, self.image_processor, self.context_len = load_pretrained_model(
            model_path, model_base, model_name, device=args.device
        )
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.num_beams = args.num_beams
        self.max_new_tokens = args.max_new_tokens
        self.action_tokenizer = ActionTokenizer(self.tokenizer)
        self.action_stat = args.action_stat
        self.double_instruction = args.double_instruction

    def compose_robot_input(self, img_static, img_gripper, instruction, robot_obs, debug=False):
        img_concat = compose_views(img_static, img_gripper)
        if debug:
            img_concat.save("./debug_img.png", "PNG")
        image_tensor = self.image_processor.preprocess(img_concat, return_tensors="pt")["pixel_values"][
            0
        ]
        image_tensor = image_tensor[None, :]
        text = "<image>\n" + instruction
        if self.double_instruction:
            text = instruction + "\n" + text
        ids = prompt_ids(text, self.tokenizer, self.action_tokenizer, robot_obs, self.action_stat)
        return ids[None], image_tensor

    @torch.inference_mode()
    def get_action(self, input_ids, images):
        tower = self.llm_robot.get_vision_tower()
        sampling = {}
        if self.temperature > 0:
            sampling = {"temperature": self.temperature, "top_p": self.top_p}
        sequences = self.llm_robot.generate(
            input_ids.to(self.llm_robot.device),
            attention_mask=torch.ones_like(input_ids, device=self.llm_robot.device),
            images=images.to(device=tower.device, dtype=tower.dtype),
            do_sample=self.temperature > 0,
            num_beams=self.num_beams,
            max_new_tokens=min(self.max_new_tokens, 35),
            use_cache=True,
            output_attentions=False,
            return_dict_in_generate=False,
            **sampling,
        )
        ids = sequences[0].cpu().numpy()
        upper = self.tokenizer.vocab_size
        if len(ids) != 35 or not np.all((ids >= upper - self.action_tokenizer.n_bins) & (ids < upper)):
            raise ValueError("CALVIN requires five complete 7-D actions in the action vocabulary")
        return self.action_tokenizer.decode_token_ids_to_actions(ids)


def create_app(policy):
    app = Flask(__name__)

    @app.post("/predict")
    def predict():
        try:

            def view(key, size):
                pixels = np.frombuffer(request.files[key].read(), dtype=np.uint8)
                return Image.fromarray(pixels.reshape(size, size, 3))

            payload = json.loads(request.files["json"].read())
            inputs = policy.compose_robot_input(
                view("img_static", 200),
                view("img_gripper", 84),
                payload["instruction"],
                payload["robot_obs"],
            )
        except (KeyError, ValueError, TypeError) as error:
            return jsonify(error=str(error)), 400
        try:
            actions = policy.get_action(*inputs)
        except ValueError as error:
            return jsonify(error=str(error)), 422
        return jsonify(actions.tolist())

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default="/reconvla/checkpoints/checkpoint",
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=35)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--action_stat",
        type=str,
        default="/data/statistics.yaml",
    )
    parser.add_argument(
        "--double_instruction", choices=["true", "false"], type=str.lower, default="true"
    )
    parser.add_argument("--port", type=int, default=9057)
    args = parser.parse_args()

    args.double_instruction = args.double_instruction == "true"
    if args.max_new_tokens < 35:
        parser.error("CALVIN requires at least 35 generated action tokens")
    create_app(LLMRobotServer(args)).run(host="127.0.0.1", port=args.port)
