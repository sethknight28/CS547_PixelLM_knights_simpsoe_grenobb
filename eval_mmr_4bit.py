
import argparse
import json
import os
import numpy as np
import torch

from torch.utils.data import DataLoader
from functools import partial
from transformers import AutoTokenizer, BitsAndBytesConfig

from model.PixelLM import PixelLMForCausalLM
from utils.dataset import collate_fn
from utils.mmr_val_dataset import MMRValDataset
from utils.matcher import match_pred
from utils.utils import intersectionAndUnionGPU
from model.llava import conversation as conversation_lib
from model.segment_anything.utils.transforms import ResizeLongestSide


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate PixelLM on the MMR validation dataset using 4-bit quantization"
    )

    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--dataset_dir", default="./dataset", type=str)
    parser.add_argument("--output_dir", default="./mmr_eval_results_4bit", type=str)

    parser.add_argument(
        "--precision",
        default="fp16",
        choices=["fp32", "bf16", "fp16"],
    )

    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--workers", default=0, type=int)

    parser.add_argument("--max_examples", default=2000, type=int)
    parser.add_argument("--max_new_tokens", default=64, type=int)

    parser.add_argument("--load_in_4bit", action="store_true")

    parser.add_argument(
        "--vision-tower",
        default="openai/clip-vit-large-patch14-336",
        type=str,
    )

    parser.add_argument("--seg_token_num", default=1, type=int)
    parser.add_argument("--image_feature_scale_num", default=2, type=int)

    parser.add_argument("--pad_train_clip_images", action="store_true", default=True)
    parser.add_argument("--resize_vision_tower", action="store_true", default=True)
    parser.add_argument("--resize_vision_tower_size", default=448, type=int)
    parser.add_argument("--vision_tower_for_mask", action="store_true", default=True)
    parser.add_argument("--separate_mm_projector", action="store_true", default=True)

    parser.add_argument("--preprocessor_config", default="", type=str)

    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        choices=["llava_v1", "llava_llama_2"],
    )

    return parser.parse_args()


def load_model(args):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PixelLM evaluation.")

    if not args.load_in_4bit:
        raise RuntimeError("Run this script with --load_in_4bit.")

    if args.precision != "fp16":
        raise RuntimeError("4-bit evaluation requires --precision fp16.")

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        args.version,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    tokenizer.pad_token = tokenizer.unk_token

    total_seg_tokens = (
        args.seg_token_num * args.image_feature_scale_num
    )

    if total_seg_tokens == 1:

        tokenizer.add_tokens("[SEG]")

        seg_token_idx = tokenizer(
            "[SEG]",
            add_special_tokens=False
        ).input_ids[0]

    else:

        new_tokens = [
            f"[SEG{i}]" for i in range(total_seg_tokens)
        ]

        tokenizer.add_tokens(new_tokens)

        seg_token_idx = [
            tokenizer(token, add_special_tokens=False).input_ids[0]
            for token in new_tokens
        ]

    torch_dtype = torch.float16

    print("Configuring 4-bit NF4 quantization...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        llm_int8_skip_modules=["visual_model"],
    )

    print("Loading PixelLM checkpoint...")

    model = PixelLMForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        vision_tower=args.vision_tower,
        seg_token_idx=seg_token_idx,
        torch_dtype=torch_dtype,
        quantization_config=quantization_config,
        device_map="auto",
        seg_token_num=args.seg_token_num,
        image_feature_scale_num=args.image_feature_scale_num,
        pad_train_clip_images=args.pad_train_clip_images,
        resize_vision_tower=args.resize_vision_tower,
        resize_vision_tower_size=args.resize_vision_tower_size,
        vision_tower_for_mask=args.vision_tower_for_mask,
        separate_mm_projector=args.separate_mm_projector,
    )

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    print("Initializing vision modules...")

    model.get_model().initialize_vision_modules(
        model.get_model().config
    )

    vision_tower = model.get_model().get_vision_tower()

    print("\n--- CLIP DEBUG INFORMATION ---")

    print(
        "Requested resize size:",
        args.resize_vision_tower_size
    )

    print(
        "Vision tower resize size:",
        vision_tower.resize_vision_tower_size
    )

    print(
        "Vision tower image size:",
        vision_tower.vision_tower.vision_model.embeddings.image_size
    )

    print(
        "Vision tower patch size:",
        vision_tower.vision_tower.vision_model.embeddings.patch_size
    )

    print("--------------------------------\n")

    # Keep the vision tower in FP16.
    vision_tower.to(
        device="cuda",
        dtype=torch_dtype
    )

    model.eval()

    print("PixelLM loaded successfully.")

    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB"
    )

    return tokenizer, model, torch_dtype


def load_validation_data(args, tokenizer):

    print("Preparing MMR validation dataset...")

    val_dataset = MMRValDataset(
        args.dataset_dir,
        tokenizer,
        args.vision_tower,
        "MMR|val",
        args.image_size,
        seg_token_num=args.seg_token_num,
        pad_val_clip_images=args.pad_train_clip_images,
        masks_process_with_clip=False,
        preprocessor_config=args.preprocessor_config,
    )

    clip_size = args.resize_vision_tower_size

    val_dataset.clip_image_processor.size["shortest_edge"] = clip_size
    val_dataset.transform_clip = ResizeLongestSide(clip_size)

    print(f"CLIP preprocessing size: {clip_size}")

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=True,
            local_rank=0,
        ),
    )

    return val_loader


def move_batch_to_cuda(batch):

    cuda_batch = {}

    for key, value in batch.items():

        if torch.is_tensor(value):

            cuda_batch[key] = value.cuda(non_blocking=True)

        elif isinstance(value, list) and value and torch.is_tensor(value[0]):

            cuda_batch[key] = [
                tensor.cuda(non_blocking=True)
                for tensor in value
            ]

        else:

            cuda_batch[key] = value

    return cuda_batch


def evaluate_mmr(args, model, tokenizer, val_loader, torch_dtype):

    os.makedirs(args.output_dir, exist_ok=True)

    model.eval()

    total_intersection = torch.zeros(2, device="cuda")
    total_union = torch.zeros(2, device="cuda")
    total_giou = torch.zeros(2, device="cuda")

    total_instances = 0
    total_images = 0

    acc_iou_list = []
    prediction_records = []

    evaluation_limit = min(
        args.max_examples,
        len(val_loader.dataset)
    )

    print(f"\nStarting evaluation of up to {evaluation_limit} images...\n")

    for index, batch in enumerate(val_loader):

        if index >= args.max_examples:
            break

        batch = move_batch_to_cuda(batch)

        images = batch["images"].to(dtype=torch_dtype)
        images_clip = batch["images_clip"].to(dtype=torch_dtype)

        input_ids = batch["input_ids"]

        label_list = batch["label_list"]
        gt_masks = batch["masks_list"]
        questions_list = batch["questions_list"]

        resize_list = batch["resize_list"]
        clip_resize_list = batch["clip_resize_list"]

        original_size_list = [
            label.shape for label in label_list
        ]

        with torch.inference_mode():

            output_ids, pred_masks, batch_seg_token_counts, mask_scores = (
                model.evaluate(
                    images_clip,
                    images,
                    input_ids,
                    resize_list,
                    clip_resize_list,
                    original_size_list,
                    max_new_tokens=args.max_new_tokens,
                    tokenizer=tokenizer,
                )
            )

        text_outputs = []

        for output_id in output_ids:

            decoded_ids = output_id[0].clone()
            decoded_ids[decoded_ids == -200] = 31999

            text_output = tokenizer.decode(
                decoded_ids,
                skip_special_tokens=False,
            )

            text_output = (
                text_output.replace("<im_patch>", "")
                .replace("\n", "")
                .replace("  ", "")
            )

            text_outputs.append(text_output)

        batch_seg_token_count = batch_seg_token_counts[0].cumsum(-1)

        batch_seg_token_count = torch.cat([
            torch.zeros(
                1,
                dtype=torch.long,
                device="cuda"
            ),
            batch_seg_token_count
        ])

        pred_mask = pred_masks[0]
        gt_mask = gt_masks[0].to(device="cuda")
        mask_score = mask_scores[0]

        questions = questions_list[0]

        gt_target_count = torch.tensor(
            questions[1],
            device="cuda",
            dtype=torch.long,
        ).cumsum(-1)

        gt_target_count = torch.cat([
            torch.zeros(
                1,
                dtype=torch.long,
                device="cuda"
            ),
            gt_target_count
        ])

        assigned_gt_masks = []
        assigned_pred_masks = []

        assign_length = []
        assign_indice = []

        for j in range(len(batch_seg_token_count) - 1):

            start_i = batch_seg_token_count[j]
            end_i = batch_seg_token_count[j + 1]

            q_start_i = gt_target_count[j]
            q_end_i = gt_target_count[j + 1]

            question_inputs = pred_mask[start_i:end_i]
            question_targets = gt_mask[q_start_i:q_end_i]

            if len(question_inputs) == 0 or len(question_targets) == 0:

                indice = (
                    np.array([], dtype=np.int64),
                    np.array([], dtype=np.int64),
                )

            else:

                indice = match_pred(
                    question_inputs.detach(),
                    question_targets.detach(),
                )

            assigned_pred_mask = question_inputs[indice[0]]
            assigned_pred_mask = (assigned_pred_mask > 0).int()

            assigned_gt_mask = question_targets[indice[1]]

            unmatched_gt = [
                i for i in range(len(question_targets))
                if i not in indice[1]
            ]

            unmatched_pred = [
                i for i in range(len(question_inputs))
                if i not in indice[0]
            ]

            unmatched_gt_masks = question_targets[unmatched_gt]
            unmatched_pred_masks = question_inputs[unmatched_pred]

            empty_gt = torch.zeros_like(unmatched_pred_masks)
            empty_pred = torch.zeros_like(unmatched_gt_masks)

            assigned_gt_mask = torch.cat(
                (assigned_gt_mask, unmatched_gt_masks)
            )

            assigned_pred_mask = torch.cat(
                (assigned_pred_mask, empty_pred)
            )

            assigned_gt_mask = torch.cat(
                (assigned_gt_mask, empty_gt)
            )

            assigned_pred_mask = torch.cat(
                (assigned_pred_mask, unmatched_pred_masks)
            )

            assigned_gt_masks.append(assigned_gt_mask)
            assigned_pred_masks.append(assigned_pred_mask)

            assign_length.extend(
                [True] * len(indice[0])
            )

            assign_length.extend(
                [False] * (
                    len(assigned_gt_mask) - len(indice[0])
                )
            )

            assign_indice.append(indice[0].tolist())

        if not assigned_gt_masks:

            print(f"Skipping image {index}: no masks to evaluate.")
            continue

        assigned_gt_masks = torch.cat(assigned_gt_masks)
        assigned_pred_masks = torch.cat(assigned_pred_masks)

        max_num = max(
            len(pred_mask),
            len(gt_mask)
        )

        if max_num == 0:

            print(f"Skipping image {index}: no predicted or ground-truth masks.")
            continue

        image_intersection = torch.zeros(2, device="cuda")
        image_union = torch.zeros(2, device="cuda")
        image_giou = torch.zeros(2, device="cuda")

        image_assign_acc = []

        for gt, pred in zip(
            assigned_gt_masks,
            assigned_pred_masks
        ):

            intersection, union, _ = intersectionAndUnionGPU(
                (pred > 0).int().contiguous(),
                gt.contiguous(),
                2,
                ignore_index=255,
            )

            image_intersection += intersection
            image_union += union

            iou = intersection / (union + 1e-5)
            iou[union == 0] += 1.0

            image_giou += iou

            image_assign_acc.append(
                (intersection.tolist(), union.tolist())
            )

        image_giou /= max_num

        total_intersection += image_intersection
        total_union += image_union

        total_giou += image_giou * max_num

        total_instances += max_num
        total_images += 1

        acc_iou_list.append(
            image_giou.tolist()
            + [max_num, batch["image_paths"][0]]
        )

        prediction_records.append({
            "image_path": batch["image_paths"][0],
            "questions": questions[0],
            "text_outputs": text_outputs,
            "assign_length": assign_length,
            "assign_indice": assign_indice,
            "assign_acc": image_assign_acc,
        })

        print(
            f"[{index + 1}/{evaluation_limit}] "
            f"{batch['image_paths'][0]} "
            f"gIoU={image_giou[1].item():.4f} "
            f"GPU={torch.cuda.memory_allocated() / 1024**3:.2f}GB"
            f"cIoU= {ciou.item():.4f}"
        )

    if total_instances == 0:
        raise RuntimeError(
            "No MMR validation images were evaluated."
        )

    ciou = total_intersection[1] / (
        total_union[1] + 1e-10
    )

    giou = total_giou[1] / total_instances

    with open(
        os.path.join(args.output_dir, "acc_list.json"),
        "w"
    ) as f:
        json.dump(acc_iou_list, f)

    with open(
        os.path.join(args.output_dir, "predictions.json"),
        "w"
    ) as f:
        json.dump(prediction_records, f)

    print("\n========== MMR VALIDATION RESULTS ==========")
    print(f"Evaluated images: {total_images}")
    print(f"gIoU: {giou.item():.4f}")
    print(f"cIoU: {ciou.item():.4f}")
    print("============================================")

    return giou.item(), ciou.item()


if __name__ == "__main__":

    args = parse_args()

    conversation_lib.default_conversation = (
        conversation_lib.conv_templates[args.conv_type].copy()
    )

    print("============================================")
    print("PixelLM 4-bit MMR Evaluation")
    print("============================================")

    print("Checkpoint:", args.version)
    print("Dataset:", args.dataset_dir)
    print("Maximum images:", args.max_examples)
    print("Maximum generated tokens:", args.max_new_tokens)

    tokenizer, model, torch_dtype = load_model(args)

    val_loader = load_validation_data(
        args,
        tokenizer
    )

    print(
        f"MMR validation images available: {len(val_loader.dataset)}"
    )

    evaluate_mmr(
        args,
        model,
        tokenizer,
        val_loader,
        torch_dtype,
    )
