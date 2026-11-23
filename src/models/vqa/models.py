"""BLIP-base VQA used as a real/fake detector, plus the shared LoRA helper and detector registry.

Qwen2-VL-2B, the second VQA model, lives in qwen_vl.py and follows the same interface.

Detection is posed as visual question answering: the model sees the image and
the question "is this image real?" and answers "yes" (real) or "no" (fake).

How BLIP answers (three blocks, all pretrained):
    1. vision encoder (ViT-B/16, 384 px)  -> one embedding per image patch
    2. question encoder (BERT-style)      -> reads the question and attends to the patches
                                             (cross-attention), so the question is "grounded"
                                             in the image
    3. answer decoder (BERT-style, causal)-> starts from a [DEC] token, attends to the
                                             question encoding, predicts the answer word

Why the answer is read from two logits instead of generated text:
generate() could return any word ("yes", "no", "2", "unknown"...). Here only the
decoder's first-step scores for "yes" and "no" are kept. That gives
    - a deterministic decision (argmax of two numbers, no string parsing),
    - a probability for each class (softmax of the two logits),
    - the same output shape as the image-only models: logits of shape (B, 2),
      column 0 = REAL, column 1 = FAKE. train.py can therefore use the same
      cross-entropy loss and argmax as every other role.
"""

import random

import torch
import torch.nn as nn
from PIL import ImageOps
from transformers import BlipForQuestionAnswering, BlipProcessor

from src.common.labels import FAKE, REAL

BLIP_VQA_ID = "Salesforce/blip-vqa-base"
QUESTION = "is this image real?"


class BLIPVQADetector(nn.Module):
    """Wraps BlipForQuestionAnswering so that model(pixel_values) -> (B, 2) logits [REAL, FAKE].

    BlipForQuestionAnswering.forward only returns a loss, not the decoder
    logits, so the three blocks are called directly here.
    """

    # LoRA targets, by module name inside BLIP:
    #   "qkv"   -> fused query/key/value projection of the 12 vision-encoder layers
    #   "query" -> query projections of self- and cross-attention in the question encoder and answer decoder
    #   "value" -> value projections of the same layers
    # The vision encoder is included on purpose: generation traces are low-level pixel
    # patterns, and a frozen vision encoder pretrained on captioning may not expose them.
    lora_targets = ["qkv", "query", "value"]
    backbone_attr = "blip"  # the attribute add_lora wraps; also the prefix of checkpoint keys

    def __init__(self, checkpoint: str = BLIP_VQA_ID, question: str = QUESTION, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.question = question
        self.blip = BlipForQuestionAnswering.from_pretrained(checkpoint, dtype=dtype)
        self.processor = BlipProcessor.from_pretrained(checkpoint)
        tok = self.processor.tokenizer

        # The question is the same for every image: tokenize once, repeat per batch.
        q = tok(question, return_tensors="pt")
        self.register_buffer("question_ids", q.input_ids, persistent=False)
        self.register_buffer("question_mask", q.attention_mask, persistent=False)

        # "yes" answers the question "is this image real?" -> REAL; "no" -> FAKE.
        answer_ids = {}
        for word in ("yes", "no"):
            ids = tok(word, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"{word!r} is not a single token: {ids}")
            answer_ids[word] = ids[0]
        order = sorted(((REAL, answer_ids["yes"]), (FAKE, answer_ids["no"])))
        self.register_buffer("answer_ids", torch.tensor([i for _, i in order]), persistent=False)
        self.decoder_start_id = self.blip.decoder_start_token_id

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.size(0)

        # 1. image patches
        image_embeds = self.blip.vision_model(pixel_values=pixel_values).last_hidden_state
        image_mask = torch.ones(image_embeds.shape[:-1], dtype=torch.long, device=image_embeds.device)

        # 2. question, cross-attending to the patches
        q_ids = self.question_ids.expand(b, -1)
        q_mask = self.question_mask.expand(b, -1)
        question_embeds = self.blip.text_encoder(
            input_ids=q_ids, attention_mask=q_mask,
            encoder_hidden_states=image_embeds, encoder_attention_mask=image_mask,
        ).last_hidden_state

        # 3. first answer token, starting from [DEC]
        start = torch.full((b, 1), self.decoder_start_id, dtype=torch.long, device=pixel_values.device)
        vocab_logits = self.blip.text_decoder(
            input_ids=start,
            encoder_hidden_states=question_embeds, encoder_attention_mask=q_mask,
        ).logits[:, -1, :]  # (B, vocab)

        return vocab_logits[:, self.answer_ids]  # (B, 2): [REAL ("yes"), FAKE ("no")]

    def make_transform(self, train: bool) -> "BlipTransform":
        return BlipTransform(self.processor, train)


def add_lora(model: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.05) -> nn.Module:
    """Freeze every pretrained weight of a detector and add trainable low-rank adapters (LoRA).

    LoRA keeps a frozen weight W and learns W + (alpha / r) * B @ A, where A and B
    are thin matrices of rank r. Only A and B are trained (BLIP-base: 1.47M of
    362.7M weights, 0.41%, with r=8), so the optimizer state stays small and the
    pretrained knowledge is not overwritten.

    Each detector names its own targets (`lora_targets`) and the attribute that
    holds the Hugging Face model (`backbone_attr`), so both VQA models get LoRA
    in the same places: the fused vision qkv and the language-side query/value.
    """
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                        target_modules=model.lora_targets, bias="none")
    setattr(model, model.backbone_attr, get_peft_model(getattr(model, model.backbone_attr), config))
    return model


class BlipTransform:
    """Canonical 224 px image -> BLIP input tensor (resized to 384 px, CLIP mean/std).

    Training adds only a horizontal flip, for the same reason as the image-only
    role: stronger augmentation would also change the generator's pixel traces.
    A class instead of a closure, so DataLoader workers can pickle it (macOS
    starts workers with spawn).
    """

    def __init__(self, processor: BlipProcessor, train: bool):
        self.image_processor = processor.image_processor
        self.train = train

    def __call__(self, img):
        if self.train and random.random() < 0.5:
            img = ImageOps.mirror(img)
        return self.image_processor(img, return_tensors="pt").pixel_values[0]


def build_detector(name: str, dtype: torch.dtype = torch.float32) -> nn.Module:
    """Detector by name; both return (B, 2) logits [REAL, FAKE] from model(pixel_values)."""
    if name == "blip_vqa_base":
        return BLIPVQADetector(dtype=dtype)
    if name == "qwen2_vl_2b":
        from .qwen_vl import QwenVLDetector  # imported here so BLIP runs without Qwen's processor deps
        return QwenVLDetector(dtype=dtype)
    raise ValueError(f"unknown model {name!r}; expected 'blip_vqa_base' or 'qwen2_vl_2b'")


DETECTOR_NAMES = ["blip_vqa_base", "qwen2_vl_2b"]
