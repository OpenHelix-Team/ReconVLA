import numpy as np
import torch

from .action_tokenizer import encode_robot_obs
from .constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX, IMAGE_TOKEN_INDEX
from .conversation import conv_qwen_2
from .mm_utils import tokenizer_image_token

ROBOT_SYSTEM = (
    "A chat between a curious human and an artificial intelligence robot. "
    "The robot provides actions to follow out the user's instructions."
)


def prompt_ids(text, tokenizer, action_tokenizer, observation=None, statistics=None):
    if text.count(DEFAULT_IMAGE_TOKEN) != 1:
        raise ValueError("Expected exactly one image in a VLA prompt")
    conv = conv_qwen_2.copy()
    conv.system = ROBOT_SYSTEM
    prefix = conv.system + conv.sep + conv.roles[0] + ": " + text
    suffix = conv.sep + conv.roles[1] + ":"
    if observation is None:
        ids = tokenizer_image_token(prefix + suffix, tokenizer)
    else:
        values = np.asarray(observation, dtype=float)
        if values.shape != (15,) or not np.isfinite(values).all():
            raise ValueError("Expected 15 finite CALVIN state components")
        state, _ = encode_robot_obs(" ".join(map(str, values)), action_tokenizer, statistics)
        ids = tokenizer_image_token(prefix + "\n", tokenizer)
        ids.extend(state)
        ids.extend(tokenizer(suffix, add_special_tokens=False).input_ids)
    if ids.count(IMAGE_TOKEN_INDEX) != 1:
        raise ValueError("Image placeholder lost during tokenization")
    return torch.tensor(ids, dtype=torch.long)


def training_tokens(sources, tokenizer, action_tokenizer, has_image, has_embody, statistics):
    if len(sources) != 1 or not has_image:
        raise ValueError("Expected one image conversation per sample")
    dialogue = sources[0]
    if [turn["from"] for turn in dialogue] != ["human", "gpt"]:
        raise ValueError("Expected a user instruction and an action response")
    text = dialogue[0]["value"]
    obs = None
    if has_embody:
        text, sep, state = text.rpartition("\n")
        if not sep:
            raise ValueError("Missing CALVIN state")
        obs = state.split()
    prefix = prompt_ids(text, tokenizer, action_tokenizer, obs, statistics)
    values = np.asarray(dialogue[1]["value"].split(), dtype=float)
    expected = 35 if has_embody else 7
    if values.size != expected or not np.isfinite(values).all():
        raise ValueError(f"Expected {expected} finite action components, got {values.size}")
    actions, _ = action_tokenizer(values)
    end = tokenizer(conv_qwen_2.sep2, add_special_tokens=False).input_ids
    if len(end) != 1:
        raise ValueError("Qwen2 tokenizer must encode <|im_end|> as one token")
    target = torch.tensor([*actions, *end], dtype=torch.long)
    ids = torch.cat((prefix, target))
    labels = ids.clone()
    labels[: len(prefix)] = IGNORE_INDEX
    return {"input_ids": ids[None], "labels": labels[None]}
