"""Qwen2-VL-2B-Instruct used as a real/fake detector, with the same interface as BLIPVQADetector.

The model receives the chat prompt
    <|im_start|>user <image> Is this image real? Answer yes or no.<|im_end|> <|im_start|>assistant
and the first answer token is read: "Yes" (REAL) or "No" (FAKE). As for BLIP,
only those two logits are kept, so model(pixel_values) returns (B, 2) logits
[REAL, FAKE] and train.py uses the same loss, argmax and P(FAKE).

How Qwen2-VL reads the image:
    1. vision encoder (ViT, 32 layers) cuts the image into 14x14-pixel patches;
       a 224x224 canonical image gives a 16x16 grid = 256 patches
    2. a merger joins each 2x2 group of patches into one token -> 64 image tokens
    3. those 64 tokens take the place of <|image_pad|> in the prompt, and the
       language model (Qwen2, 28 layers) reads image and question as one sequence

Why the Instruct checkpoint and not the base one: the detector reads the first
token of the answer. The Instruct model is trained to answer a question in the
chat format, so its first token is reliably "Yes" or "No" (checked on Defactify);
the base model has no such guarantee.

Every image in this project is 224x224 after the canonical preprocessing, so
every sample has the same 64 image tokens and the prompt is tokenized once.
QwenTransform checks the grid and raises if an image of another size arrives.
"""

import random

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from src.common.labels import FAKE, REAL
from src.common.preprocessing import DEFAULT_CONFIG

QWEN2_VL_ID = "Qwen/Qwen2-VL-2B-Instruct"
QUESTION = "Is this image real? Answer yes or no."


class QwenTransform:
    """Canonical 224 px image -> Qwen2-VL patch tensor of shape (256, 1176).

    1176 = 3 channels x 2 frames x 14 x 14: Qwen2-VL treats a still image as a
    two-frame video, so each patch is flattened from a 2x14x14 RGB block.
    Training adds only a horizontal flip, as for BLIP and the image-only models.
    """

    def __init__(self, processor, train: bool, expected_grid=(1, 16, 16)):
        self.image_processor = processor.image_processor
        self.train = train
        self.expected_grid = list(expected_grid)

    def __call__(self, img):
        if self.train and random.random() < 0.5:
            img = ImageOps.mirror(img)
        out = self.image_processor(images=img, return_tensors="pt")
        grid = out["image_grid_thw"][0].tolist()
        if grid != self.expected_grid:
            raise ValueError(f"image grid {grid} != {self.expected_grid}; is the image not canonical 224x224?")
        return out["pixel_values"]


class QwenVLDetector(nn.Module):
    """Wraps Qwen2VLForConditionalGeneration so that model(pixel_values) -> (B, 2) logits [REAL, FAKE]."""

    # Same LoRA placement as BLIP: fused vision qkv (32 layers) + language-model
    # query/value projections (28 layers).
    lora_targets = ["qkv", "q_proj", "v_proj"]
    backbone_attr = "qwen"

    def __init__(self, checkpoint: str = QWEN2_VL_ID, question: str = QUESTION, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.question = question
        self.qwen = Qwen2VLForConditionalGeneration.from_pretrained(checkpoint, dtype=dtype)
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        tok = self.processor.tokenizer

        # Tokenize the prompt once, with a blank canonical image, so it holds the right number of image tokens.
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        size = DEFAULT_CONFIG.size
        probe = self.processor(text=[prompt], images=[Image.new("RGB", (size, size))], return_tensors="pt")
        self.register_buffer("prompt_ids", probe["input_ids"], persistent=False)
        self.register_buffer("image_grid", probe["image_grid_thw"], persistent=False)
        # 1 where a token is an image token, 0 for text. M-RoPE (Qwen2-VL's position encoding)
        # needs it to give image tokens 2-D (row, column) positions and text tokens 1-D ones.
        self.register_buffer("mm_token_type_ids", probe["mm_token_type_ids"], persistent=False)

        # "Yes" answers "Is this image real?" -> REAL; "No" -> FAKE. Both are single tokens.
        answer_ids = {}
        for word in ("Yes", "No"):
            ids = tok(word, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"{word!r} is not a single token: {ids}")
            answer_ids[word] = ids[0]
        order = sorted(((REAL, answer_ids["Yes"]), (FAKE, answer_ids["No"])))
        self.register_buffer("answer_ids", torch.tensor([i for _, i in order]), persistent=False)

    def enable_gradient_checkpointing(self) -> None:
        """Recompute activations in the backward pass: less memory, about 30% more time.

        Non-reentrant checkpointing works with frozen inputs, so no extra hook
        is needed to make the input embeddings require gradients.
        """
        self.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.size(0)  # pixel_values: (B, 256, 1176) from QwenTransform + default collate
        ids = self.prompt_ids.expand(b, -1)
        out = self.qwen(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            mm_token_type_ids=self.mm_token_type_ids.expand(b, -1),
            pixel_values=pixel_values.flatten(0, 1).to(self.qwen.dtype),
            image_grid_thw=self.image_grid.expand(b, -1),
            logits_to_keep=1,  # only the last position: the first answer token
        )
        return out.logits[:, -1, self.answer_ids].float()  # (B, 2): [REAL ("Yes"), FAKE ("No")]

    def make_transform(self, train: bool) -> QwenTransform:
        return QwenTransform(self.processor, train, expected_grid=self.image_grid[0].tolist())
