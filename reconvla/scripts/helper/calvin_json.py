import os
import json
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
from PIL import Image
import shortuuid
import random
import yaml
import shutil
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon.calvin_views import compose_views

def get_llm_data(
    instruction: str,
    task: str,
    split: str,
    sample_contact: str,
    sample_crop: str,
    next_actions: list,
    robot_obs: np.array,
):
    flattened_actions = [action.flatten() for action in next_actions]
    flattened_actions = np.hstack(flattened_actions)
    actions_string = " ".join(map(str, flattened_actions))
    flattened_robot_obs = robot_obs.flatten()
    robot_obs_string = " ".join(map(str, flattened_robot_obs))

    llm_item = {
        "id": Path(sample_contact).stem,
        "image": str(Path(split) / sample_contact),
        "image_target": str(Path(split)  / "crop" / sample_crop),
        "conversations": [
            {
                "from": "human",
                "value": instruction + "\n" + "<image>\n" + instruction + "\n" + robot_obs_string,
            },
            {"from": "gpt", "value": actions_string},
        ],
        "embody": True,
    }

    return llm_item

def process_episide(episode: tuple, all_data_path: Path, task_data_path: Path, processed_dir: Path, split: str, future_k: int = 5):
    llm_data_list = []
    all_data_path = Path(all_data_path)
    processed_dir = Path(processed_dir)
    ann, task, index_range = episode[0], episode[1], episode[2]

    for i, step in enumerate(tqdm(range(index_range[0], index_range[1] + 1))):
        next_actions = []
        step_data = f"episode_{str(step).zfill(7)}.npz"
        step_data =  all_data_path / split / step_data
        assert step_data.exists(), "Invalid data path"

        step_crop_jpg = task_data_path / 'crop' / f"frame_{str(step).zfill(7)}.jpg"
        step_crop_png = task_data_path / 'crop' / f"frame_{str(step).zfill(7)}.png"

        if step_crop_jpg.exists():
            step_crop = step_crop_jpg
        elif step_crop_png.exists():
            step_crop = step_crop_png
        else:
            step_crop = step_crop_jpg
            print(f"[Warning] Crop image does not exist yet: {step_crop_jpg} or {step_crop_png}", flush=True)
            continue

        for delta in range(future_k):
            future_step = step + delta
            future_data = "episode_" + str(future_step).zfill(7) + ".npz"
            future_data = all_data_path / split / future_data
            if future_step <= index_range[1]:
                assert future_data.exists(), "Invalid data path"
                with np.load(future_data) as record:
                    actions = record["rel_actions"]
            else:
                break
            next_actions.append(actions)
        
        if len(next_actions) < future_k:
            pad_num = future_k - len(next_actions)
            pad_action = next_actions[-1]
            next_actions.extend([pad_action] * pad_num)
        assert len(next_actions) == future_k, "Invalid future actions"

        with np.load(step_data) as total_data:
            rgb_static = total_data["rgb_static"]
            rgb_gripper = total_data["rgb_gripper"]
            robot_obs = total_data["robot_obs"]


        img_gripper = Image.fromarray(rgb_gripper)
        img_concat = compose_views(Image.fromarray(rgb_static), img_gripper)
        with Image.open(step_crop) as img_crop:
            img_target = compose_views(img_crop, img_gripper)

        uuid = shortuuid.ShortUUID().random(length=7)
        sample_img_contact = uuid + "_" + str(step).zfill(7) + ".jpg"
        os.makedirs(
            processed_dir / all_data_path.stem / f"vla_processed_r{future_k}" / split,
            exist_ok=True,
        )
        img_concat.save(
            processed_dir
            / all_data_path.stem
            / f"vla_processed_r{future_k}"
            / split
            / sample_img_contact
        )

        sample_img_crop = uuid + "_" + str(step).zfill(7) + ".jpg"
        os.makedirs(
            processed_dir / all_data_path.stem / f"vla_processed_r{future_k}"  / split / "crop",
            exist_ok=True,
        )
        img_target.save(
            processed_dir
            / all_data_path.stem
            / f"vla_processed_r{future_k}"
            / split
            / "crop"
            / sample_img_crop
        )


        llm_item = get_llm_data(
            ann, 
            task, 
            split, 
            sample_img_contact, 
            sample_img_crop,
            next_actions, 
            robot_obs
        )
        llm_data_list.append(llm_item)
    return llm_data_list



def build_json_lang(origin_data_path, crop_data_path, processed_dir, processed_json_path, future_k, debug):
    crop_data_path = Path(crop_data_path)
    if future_k < 1:
        raise ValueError("future_k must be positive")
    processed_json_path = Path(processed_json_path)
    for split in ["training", "validation"]:
        subtasks = sorted((crop_data_path / split).glob("*"))
        subtasks = [st for st in subtasks if st.is_dir()]

        if not subtasks:
            if split == "training":
                raise ValueError(f"No training tasks under {crop_data_path / split}")
            continue
        llm_data_list = []

        for task_dir in tqdm(subtasks, desc="Task", position=0):
            task_data_path = task_dir
            lang_info = task_dir / "lang_ann" / "lang_ann.yaml"
            assert lang_info.exists(), "Valid Lang_info Path"

            with open(lang_info, 'r') as file:
                data = yaml.safe_load(file)
                lang_ann = data['ann']          
                lang_index = data['indx']  
                lang_task = data['task']       


            if debug:
                lang_index = [lang_index[0], min(lang_index[0]+1, lang_index[1])]
            llm_data_list.extend(process_episide(
                (lang_ann, lang_task, lang_index), origin_data_path, task_data_path,
                processed_dir, split, future_k
            ))

        if not llm_data_list:
            raise ValueError(f"No usable {split} samples. Check crop and episode paths.")
        target_file = processed_json_path / f"{split}_r{future_k}.json"
        target_file.parent.mkdir(parents=True, exist_ok=True)
        print("--------------------writing json-------------------")
        with open(target_file, "w") as json_file:

            json.dump(llm_data_list, json_file, indent=4)
        
    



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load the original calvin data and convert it into a json file."
    )
    parser.add_argument(
        "--calvin_original_data_path",
        type=str,
        help="Path to the calvin dataset directory.",
        default="/share/user/iperror/data/task_ABC_D",
    )
    parser.add_argument(
        "--calvin_crop_data_path",
        type=str,
        help="Path to the crop dataset directory.",
        default="/share/user/iperror/data/calvin_dataset_ABC_D/crop_img/task_ABC_D",
    )
    parser.add_argument(
        "--calvin_processed_directory",
        type=str,
        help="Path to the calvin processed directory.",
        default="/share/user/iperror/data/calvin_dataset_ABC_D/process_data_ABC_D",
    )
    parser.add_argument(
        "--calvin_processed_json_path",
        type=str,
        help="Path to the calvin processed json file.",
        default="/data/user/wsong890/user68/project/rossvla/playground/task_ABC_D/processdata_json",
    )
    parser.add_argument(
        "--future_k",
        type=int,
        help="Future k.",
        default=5,
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Process at most two frames per task.",
        default=False,
    )

    
    args = parser.parse_args()
    random.seed(1234)
    np.random.seed(1234)
    build_json_lang(   
                    args.calvin_original_data_path, 
                    args.calvin_crop_data_path,
                    args.calvin_processed_directory, 
                    args.calvin_processed_json_path, 
                    args.future_k, 
                    args.debug
                    )
