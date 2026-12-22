import argparse
from collections import Counter, defaultdict
import logging
import os
from pathlib import Path
import sys
import time
import requests
from PIL import Image
import json
import random
from datetime import datetime
import cv2 
import calvin_agent
from calvin_agent.models.calvin_base_model import CalvinBaseModel

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from .calvin_metrics import load_questions, question_ids
from .utils import (
    collect_plan,
    count_success,
    create_tsne,
    get_default_model_and_env,
    get_env_state_for_initial_condition,
    get_log_dir,
    join_vis_lang,
    print_and_save,
)
from calvin_agent.utils.utils import get_all_checkpoints, get_checkpoints_for_epochs, get_last_checkpoint
import hydra
import numpy as np
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from termcolor import colored
import math
from tqdm.auto import tqdm

from calvin_env.envs.play_table_env import get_env


SPEAKER_LIST_EVAL =[1089, 1221, 1580, 237, 2961, 3729, 4507, 5105, 5683, 6829, 7127, 
                    8224, 8463, 1188, 1284, 1995, 260, 3570, 4077, 4970, 5142, 61, 
                    6930, 7176, 8230, 8555, 121, 1320, 2300, 2830, 3575, 4446, 4992,
                    5639, 672, 7021, 7729, 8455, 908]

def get_chunk(lst, n, k):
    if not 0 <= k < n <= len(lst):
        raise ValueError("Expected 0 <= chunk_idx < num_chunks <= number of questions")
    size = math.ceil(len(lst) / n)
    if size * (n - 1) >= len(lst):
        return lst[k * len(lst) // n:(k + 1) * len(lst) // n]
    return lst[k * size:(k + 1) * size]


logger = logging.getLogger(__name__)

MAX_ENV_STEPS = 360
EP_LEN = None


def get_epoch(checkpoint):
    if "=" not in checkpoint.stem:
        return "0"
    return checkpoint.stem.split("=")[1]


def make_env(dataset_path):
    val_folder = Path(dataset_path) / "validation"
    return get_env(val_folder, show_gui=False)


class CustomModel(CalvinBaseModel):
    def __init__(self, url=None,not_action_chunk=False):
        self.predict_url = url + '/predict'
        self.not_action_chunk=not_action_chunk

    def reset(self):
        pass

    def step(self, obs, goal):
        """
        Args:
            obs: environment observations
            goal: embedded language goal
        Returns:
            action: predicted action
        """
        img_static = obs["rgb_obs"]["rgb_static"]
        img_gripper = obs["rgb_obs"]["rgb_gripper"]
        robot_obs_data = obs["robot_obs"].tolist()
        img_static_data = img_static.tobytes()
        img_gripper_data = img_gripper.tobytes()

        payload = {"instruction": goal, "robot_obs": robot_obs_data}

        files = {
            "json": json.dumps(payload),
            "img_static": ("img_stat.txt", img_static_data, "text/plain"),
            "img_gripper": ("img_grip.txt", img_gripper_data, "text/plain"),
        }

        cnt = 0
        while True:
            try:
                action = requests.post(self.predict_url, files=files, timeout=(5, 120))
                if 400 <= action.status_code < 500:
                    raise ValueError(f"Prediction rejected ({action.status_code}): {action.text[:300]}")
                if action.status_code == 200:
                    action = action.json()
                    needed = 7 if self.not_action_chunk else 35
                    if (not isinstance(action, list) or len(action) < needed or
                            not all(type(x) in (int, float) and math.isfinite(x) for x in action[:needed])):
                        raise ValueError(f"Expected at least {needed} finite action values")
                    action = action[:needed]
                    break
                else:
                    print("Retry 1")
            except requests.RequestException:
                print("Retry 2")
            time.sleep(1)
            cnt += 1
            if cnt >= 20:
                raise ValueError("Connection Error.")

        action_set = np.array_split(np.array(action), 1 if self.not_action_chunk else 5)
        for elem in action_set:
            elem[-1] = 1.0 if elem[-1] > 0 else -1.0
        return action_set


def evaluate_policy(model, env, epoch, questions, num_chunks, chunk_idx, save_name, eval_log_dir=None, debug=False, create_plan_tsne=False,save_dir=None):
    """
    Run this function to evaluate a model on the CALVIN challenge.

    Args:
        model: Must implement methods of CalvinBaseModel.
        env: (Wrapped) calvin env.
        epoch:
        eval_log_dir: Path where to log evaluation results. If None, logs to /tmp/evaluation/
        debug: If True, show camera view and debug info.
        create_plan_tsne: Collect data for TSNE plots of latent plans (does not work for your custom model)

    Returns:
        Dictionary with results
    """
    conf_dir = Path(calvin_agent.__path__[0]).resolve().parent / "conf"
    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(task_cfg)
    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")

    eval_log_dir = get_log_dir(eval_log_dir)
    eval_sequences = questions
    results = []
    plans = defaultdict(list)

    if not debug:
        eval_sequences = tqdm(eval_sequences, position=0, leave=True)
    count=0
    for initial_state, eval_sequence in eval_sequences:
        result = evaluate_sequence(env, model, task_oracle, initial_state, eval_sequence, val_annotations, plans, debug,False,count,save_dir)
        results.append(result)
        if not debug:
            eval_sequences.set_description(
                " ".join([f"{i + 1}/5 : {v * 100:.1f}% |" for i, v in enumerate(count_success(results))]) + "|"
            )
        count=count+1

    if create_plan_tsne:
        create_tsne(plans, eval_log_dir, epoch)

    results_path = eval_log_dir / "results"
    results_path.mkdir(exist_ok=True)
    results_avg = sum(results) / len(results)
    print("results_avg:",results_avg)
    current_time = datetime.now()

    timestamp = current_time.strftime("%Y%m%d%H%M%S%f")
    results_name=f"{save_name}_{num_chunks}_{chunk_idx}_{timestamp}.json"
    results_complete_path=results_path / results_name

    metadata = dict(num_chunks=num_chunks, chunk_idx=chunk_idx, question_ids=question_ids(questions),
                    protocol=dict(max_env_steps=MAX_ENV_STEPS, max_model_calls=EP_LEN,
                                  single_action=getattr(model, "not_action_chunk", False)))
    return print_and_save(results, questions, results_complete_path, epoch=epoch, metadata=metadata)


def evaluate_sequence(env, model, task_checker, initial_state, eval_sequence, val_annotations, plans, debug, audio_mode=False,count=0,save_dir=None):
    """
    Evaluates a sequence of language instructions.
    """
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    success_counter = 0
    if debug:
        time.sleep(1)
        print(f"Evaluating sequence: {' -> '.join(eval_sequence)}")
        print("Subtask: ", end="")
    for subtask in eval_sequence:
        spk_id = str(random.choice(SPEAKER_LIST_EVAL)) if audio_mode else None
        success = rollout(env, model, task_checker, subtask, val_annotations, plans, debug, spk_id,success_counter,count,save_dir)
        if success:
            success_counter += 1
        else:
            return success_counter
    return success_counter
def rollout(env, model, task_oracle, subtask, val_annotations, plans, debug, spk_id,success_counter,count,save_dir):
    """
    Run the actual rollout on one subtask (which is one natural language instruction).
    """
    if debug:
        print(f"{subtask} ", end="")
        time.sleep(0.5)
    obs = env.get_obs()

    lang_annotation = val_annotations[subtask][0]
    lang_annotation = [lang_annotation, spk_id] if spk_id is not None else lang_annotation
    model.reset()
    start_info = env.get_info()
    frames_static = []
    frames_gripper = []
    env_steps = 0
    calls = 0
    while env_steps < MAX_ENV_STEPS and (EP_LEN is None or calls < EP_LEN):
        prediction = model.step(obs, lang_annotation)
        calls += 1
        actions = prediction if isinstance(prediction, list) else [prediction]
        if not actions:
            raise ValueError("Empty action chunk")
        for action in actions:
            if env_steps >= MAX_ENV_STEPS:
                break
            env_steps += 1
            obs, _, _, current_info = env.step(action)
            if debug:
                img_static = obs["rgb_obs"]["rgb_static"]
                img_gripper = obs["rgb_obs"]["rgb_gripper"]
                img_static = Image.fromarray(img_static)
                img_gripper = Image.fromarray(img_gripper)
                frames_static.append(img_static)
                frames_gripper.append(img_gripper)
            if env_steps == 1:
                collect_plan(model, plans, subtask)

            current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
            if len(current_task_info) > 0:
                if debug:
                    print(colored("success", "green"), end=" ")
                    save_video(frames_static, frames_gripper, subtask, success=True,success_counter=success_counter,count=count,save_dir=save_dir)
                return True
    if debug:
        print(colored("fail", "red"), end=" ")
        save_video(frames_static, frames_gripper, subtask, success=False,success_counter=success_counter,count=count,save_dir=save_dir)
        
    return False
def save_video(frames_static, frames_gripper, subtask_name, success, fps=10, save_dir="/video",success_counter=0,count=0):
    if not frames_static or not frames_gripper:
        return

    os.makedirs(save_dir, exist_ok=True)
    img_np = np.array(frames_static[0])
    height, width, channels = img_np.shape
    status = "success" if success else "fail"
    filename_static = os.path.join(save_dir, f"{count}_{success_counter}_{subtask_name.replace(' ', '_')}_{status}_static.mp4")
    filename_gripper = os.path.join(save_dir, f"{count}_{success_counter}_{subtask_name.replace(' ', '_')}_{status}_gripper.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer_static = cv2.VideoWriter(filename_static, fourcc, fps, (width, height))
    writer_gripper = cv2.VideoWriter(filename_gripper, fourcc, fps, (width, height))

    for frame_static, frame_gripper in zip(frames_static, frames_gripper):
        frame_static_np = np.array(frame_static)
        frame_gripper_np = np.array(frame_gripper)

        bgr_frame_static = cv2.cvtColor(frame_static_np, cv2.COLOR_RGB2BGR)
        bgr_frame_gripper = cv2.cvtColor(frame_gripper_np, cv2.COLOR_RGB2BGR)

        writer_static.write(bgr_frame_static)
        writer_gripper.write(bgr_frame_gripper)
    writer_static.release()
    writer_gripper.release()
    print(f"\n[INFO] Saved video: {filename_static} and {filename_gripper}")

def main():
    global EP_LEN, MAX_ENV_STEPS
    seed_everything(0, workers=True)  # type:ignore
    parser = argparse.ArgumentParser(description="Evaluate a trained model on multistep sequences with language goals.")
    parser.add_argument("--dataset_path", type=str, default="/data/task_ABC_D")
    # arguments for loading default model
    parser.add_argument(
        "--train_folder", type=str, help="If calvin_agent was used to train, specify path to the log dir."
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        help="Comma separated list of epochs for which checkpoints will be loaded",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path of the checkpoint",
    )
    parser.add_argument(
        "--last_k_checkpoints",
        type=int,
        help="Specify the number of checkpoints you want to evaluate (starting from last). Only used for calvin_agent.",
    )

    parser.add_argument("--eval_log_dir", default="./log", type=str, help="Where to log the evaluation results.")
    parser.add_argument("--device", default=0, type=int, help="CUDA device")
    parser.add_argument("--question_file", type=str, default=str(Path(__file__).with_name("question.json")))
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--port", type=int, default=None)

    
    parser.add_argument(
        "--not_action_chunk", action="store_true", help="not_action_chunk."
    )
    # arguments for loading custom model or custom language embeddings
    parser.add_argument(
        "--custom_model", action="store_true", help="Use this option to evaluate a custom model architecture."
    )

    parser.add_argument("--debug", action="store_true", help="Print debug info and visualize environment.")
    parser.add_argument("--save_dir", type=str, default="./video", help="Save the video to the specified directory.")
    parser.add_argument("--save_name", type=str, default="abc_d")
    parser.add_argument("--ep_len", type=int, default=None, help="Optional additional limit on model calls per subtask")
    parser.add_argument("--max_env_steps", type=int, default=360, help="Max env.step calls per subtask")
    parser.add_argument("--sequence_start", type=int, default=0)
    parser.add_argument("--num_sequences", type=int, default=500)
    args = parser.parse_args()
    EP_LEN = args.ep_len
    MAX_ENV_STEPS = args.max_env_steps
    if MAX_ENV_STEPS < 1 or (EP_LEN is not None and EP_LEN < 1):
        parser.error("step limits must be positive")
    not_action_chunk = args.not_action_chunk
    data = load_questions(args.question_file, args.sequence_start, args.num_sequences)
    questions = get_chunk(data, args.num_chunks, args.chunk_idx)
    if args.custom_model:
        model = CustomModel(f"http://127.0.0.1:{args.port}",not_action_chunk)
        env = make_env(args.dataset_path)
        evaluate_policy(model, env, 0, questions, args.num_chunks, args.chunk_idx, args.save_name, args.eval_log_dir, debug=args.debug,create_plan_tsne=False,save_dir=args.save_dir)
    else:
        assert "train_folder" in args

        checkpoints = []
        if args.checkpoints is None and args.last_k_checkpoints is None and args.checkpoint is None:
            print("Evaluating model with last checkpoint.")
            checkpoints = [get_last_checkpoint(Path(args.train_folder))]
        elif args.checkpoints is not None:
            print(f"Evaluating model with checkpoints {args.checkpoints}.")
            checkpoints = get_checkpoints_for_epochs(Path(args.train_folder), args.checkpoints)
        elif args.checkpoints is None and args.last_k_checkpoints is not None:
            print(f"Evaluating model with last {args.last_k_checkpoints} checkpoints.")
            checkpoints = get_all_checkpoints(Path(args.train_folder))[-args.last_k_checkpoints :]
        elif args.checkpoint is not None:
            checkpoints = [Path(args.checkpoint)]

        env = None
        for checkpoint in checkpoints:
            epoch = get_epoch(checkpoint)
            model, env, _ = get_default_model_and_env(
                args.train_folder,
                args.dataset_path,
                checkpoint,
                env=env,
                device_id=args.device,
            )
            evaluate_policy(model, env, epoch, questions, args.num_chunks, args.chunk_idx,
                            args.save_name, eval_log_dir=args.eval_log_dir, debug=args.debug,
                            create_plan_tsne=True, save_dir=args.save_dir)
            

if __name__ == "__main__":
    main()
