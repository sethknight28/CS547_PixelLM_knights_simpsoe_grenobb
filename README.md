# CS547 Project: PixelLM Evaluation on MMR
# This is a fork created for a CS 547 class project at SUNY Polytechnic
# Brendan Grenoble, Edward Simpson, Seth Knight

### Objective

Evaluate the pretrained PixelLM-7B model on the MMR validation dataset without fine-tuning. This experiment evaluates PixelLM on a dataset not used in the original experiment.

The evaluation reports:
- **gIoU:** Average per-instance intersection over union.
- **cIoU:** Global intersection over union across evaluated masks.

No MMR training is performed for this experiment.

## 1. Hardware Requirements

Run the evaluation on a Windows machine with:
- A compatible NVIDIA GPU with sufficient VRAM for PixelLM-7B.
- CUDA-compatible PyTorch.
- Enough system RAM and disk space for the model checkpoint and dataset.

The PixelLM-7B checkpoint contains approximately 13.76 GB of model weight shards. Actual GPU memory requirements are higher than the checkpoint size.

The evaluation script requires CUDA and will stop if CUDA is unavailable. 

## 2. Create the Environment

Use Python 3.10:

`conda create -n pixellm python=3.10 -y`
`conda activate pixellm`

Install PyTorch 2.0.1 with CUDA 11.7 and matching torchvision:

`pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117`

Install build tools:

`pip install "setuptools<70.0.0" wheel`
`pip install -U openmim`

Install the project dependencies:

When installing the dependencies on Windows, some packages may be missing or have compatibility issues.

### Windows-specific dependency adjustments

The following additional packages were installed successfully during Windows testing:

`pip install accelerate==0.21.0`

`pip install scipy`

`pip install scikit-image`

The Accelerate version is pinned because the newer installed version caused an import error involving huggingface_hub and PEFT.

The scikit-image installation may upgrade Pillow to an incompatible version. Check the installed dependencies using:

pip check

Make sure to follow this order otherwise the dependices get upgraded/downgraded causing incompatable errors

`pip install -r requirements.txt`

`mim install mmcv==2.0.0`

`conda install -c conda-forge pycocotools=2.0.6`

`pip install -r requirements.txt`

`pip install pillow==10.1.0`

`python -m pip install --force-reinstall --no-cache-dir --no-deps scipy==1.11.4`

`pip install transformers==4.31.0`

`pip install bitsandbytes==0.43.2`

The requirements file specifies MMCV 2.0.0 using the CUDA 11.7 / PyTorch 2.0 wheel index.

If MMCV installation fails, consult the official OpenMMLab installation instructions:

## 3. Obtain the Pretrained PixelLM-7B Checkpoint

Download the official pretrained PixelLM-7B checkpoint from Hugging Face:

https://huggingface.co/maverickrzw/PixelLM-7B/tree/main/hf_model

**Where to put the downloaded checkpoint:**

1. Open the cloned PixelLM project repository.
2. Inside the repository's root directory, create a folder named `runs`.
3. Inside `runs`, create a folder named `PixelLM-7B`.
4. Download the contents of the Hugging Face `hf_model` directory into a folder named `hf_model` inside `runs/PixelLM-7B`.

The final directory structure must look like this:

CS547_PixelLM_knights_simpsoe_grenobb/
└── runs/
    └── PixelLM-7B/
        └── hf_model/
            ├── config.json
            ├── generation_config.json
            ├── pytorch_model-00001-of-00002.bin
            ├── pytorch_model-00002-of-00002.bin
            ├── pytorch_model.bin.index.json
            ├── tokenizer.model
            └── other tokenizer files

The `hf_model` directory must contain the checkpoint files directly, including `config.json` and both model weight shards. Do not create an additional `hf_model` directory inside it.

The evaluation script loads the checkpoint using the path supplied through `--version`. When running the evaluation script, pass the checkpoint directory using the --version argument:

--version ./runs/PixelLM-7B/hf_model

This argument is included in the full evaluation command in Section 5.

Do not use a base LLaVA checkpoint in place of the pretrained PixelLM checkpoint.

## 4. Prepare the MMR Dataset

The MMR dataset is provided by the authors of the MMR research project.

**Official dataset source:**

https://github.com/jdg900/MMR

### Download the MMR annotations

1. Visit the official MMR GitHub repository.
2. Find the MMR Dataset download section.
3. Follow the Google Drive download link provided by the authors.
4. Download and extract the dataset.
5. Place the extracted JSON annotation files in a folder named `MMR dataset` in the root of this PixelLM repository.

The folder should contain:

MMR dataset/
├── MMR_train.json
├── MMR_val.json
├── MMR_test_mixed.json
├── MMR_test_obj_only.json
└── MMR_test_part_only.json

### Download the MMR validation images
The MMR JSON annotations reference images from the COCO dataset. Instead of downloading the entire COCO image collection, this project includes download_mmr_images.py, which automatically downloads only the images referenced in the MMR validation annotations.

First, make sure the validation annotation file is located at:

MMR dataset/MMR_val.json

From the root of the PixelLM repository, run:

`python download_mmr_images_windows.py`

The script:

1. Reads image filenames and download URLs from `MMR_val.json`.
2. Downloads the required validation images.
3. Creates the necessary directories automatically.
4. Skips images that have already been downloaded.
5. Reports download progress and any failed downloads.

The images are automatically saved in:

dataset/refer_seg/images/mscoco/images/train2017/

The total validation images that will be downloaded is `2404`.

The resulting directory structure should look like:

dataset/
└── refer_seg/
    └── images/
        └── mscoco/
            └── images/
                └── train2017/
                    ├── 000000000061.jpg
                    └── ...

The image paths in the MMR annotations are relative to the COCO images directory. For example:

train2017/000000000061.jpg

**Note:** The download script downloads images for the MMR validation split only. The MMR training annotations and training images are not required because this experiment evaluates the pretrained model without fine-tuning.

## 5. Run the Evaluation

From the repository root, activate the environment and run:

conda activate pixellm

python eval_mmr.py 
    --version ./runs/PixelLM-7B/hf_model 
    --dataset_dir ./dataset 
    --output_dir ./mmr_eval_results 
    --precision fp16 
    --workers 0
    --max_examples 100
    --load_in_4bit

**Note:** One line command version
python eval_mmr.py --version ./runs/PixelLM-7B/hf_model --dataset_dir ./dataset --output_dir ./mmr_eval_results --precision fp16 --workers 0 --max_examples 100 --load_in_4bit

To add more or less of validation images for the evaluation, change the number in --max_examples to your preferred number e.g. --max_examples 100 runs 100 images. 


The script:

1. Loads the pretrained PixelLM checkpoint.
2. Loads the MMR validation dataset.
3. Runs inference on each validation image.
4. Matches predicted masks with ground-truth masks.
5. Calculates gIoU and cIoU.
6. Saves evaluation results.

The default precision is bfloat16. If the GPU does not support bfloat16, try `--precision fp16` if supported by the model and GPU.

## 6. Evaluation Outputs

The output directory contains:

mmr_eval_results/
├── acc_list.json
└── predictions.json

- `acc_list.json` stores per-image IoU results and evaluation counts.
- `predictions.json` stores prediction and mask-matching information.

The terminal reports:
- Number of evaluated images.
- Final gIoU.
- Final cIoU.

Record the final metrics and the GPU/model configuration used when the evaluation is successfully completed.

## 7. Experiment Results

**Status: Evaluation pipeline prepared; full GPU evaluation and metrics still pending.**

| Metric | Result |
|---|---|
| Evaluated validation images | Pending |
| gIoU | Pending |
| cIoU | Pending |
| GPU used | Pending |
| Precision | bfloat16 (planned) |




# PixelLM
> #### Zhongwei Ren\*, Zhicheng Huang\*, Yunchao Wei<sup>&dagger;</sup>, Yao Zhao, Dongmei Fu, Jiashi Feng, and Xiaojie Jin\*<sup>&dagger;</sup><sup>&ddagger;</sup>
> \* Equally contributing first authors, <sup>&dagger;</sup>Correspondence, <sup>&ddagger;</sup>Project Lead

> Beijing Jiaotong University, University of Science and Technology Beijing, ByteDance, Peng Cheng Laboratory

<font size=7><div align='center' > <a href=https://arxiv.org/abs/2312.02228>**Paper**</a> | <a href="https://huggingface.co/maverickrzw/PixelLM-13B/tree/main">**Models**</a> | [**Training**](#training) | [**Inference**](#inference)  [**Dataset**](#dataset) | <a href="https://pixellm.github.io/">**Project Page**</a></div></font>

<img width="1000" alt="image" src='fig/results_show_v5.png'>

## :fire: News
* **[2023.02.27]** Our PixelLM has been accepted by CVPR 2024!
* **[2023.12]** We release the code and dataset.

  
# Highlight

1. We present PixelLM, a novel LMM for pixel-level reasoning and understanding. PixelLM proficiently handles tasks with an arbitrary number of open-set targets and diverse reasoning complexities. Its design maintains the fundamental structure of LMMs while avoiding additional, costly segmentation models, enhancing both efficiency and transferability to diverse applications. 

2. We construct MUSE, a high-quality multi-target reasoning segmentation dataset, facilitating model training and evaluation in future research. Utilizing a GPT-4V-aided data curation pipeline, we create 246k question-answer pairs, covering 0.9 million instances. Our extensive ablation studies confirm the dataset's effectiveness in stimulating the model’s pixel reasoning capabilities.

3. PixelLM achieves new state-of-the-art results across a spectrum of benchmarks, significantly surpassing competing methods.


# Introduction
While large multimodal models (LMMs) have achieved remarkable progress, generating pixel-level masks for image reasoning tasks involving multiple open-world targets remains a challenge. To bridge this gap, we introduce PixelLM, an effective and efficient LMM for pixel-level reasoning and understanding. Central to PixelLM is a novel, lightweight pixel decoder and a comprehensive segmentation codebook. The decoder efficiently produces masks from the hidden embeddings of the codebook tokens, which encode detailed target-relevant information. With this design, PixelLM harmonizes with the structure of popular LMMs and avoids the need for additional costly segmentation models. Furthermore, we propose a target refinement loss to enhance the model's ability to differentiate between multiple targets, leading to substantially improved mask quality. To advance research in this area, we construct MUSE, a high-quality multi-target reasoning segmentation benchmark. PixelLM excels across various pixel-level image reasoning and understanding tasks, outperforming well-established methods in multiple benchmarks, including MUSE, single-
and multi-referring segmentation. Comprehensive ablations confirm the efficacy of each proposed component.

# Video
[![IMAGE ALT TEXT](http://img.youtube.com/vi/sw2co_xaqPA/0.jpg)](https://www.youtube.com/watch?v=sw2co_xaqPA "PixelLM Demo")


# Architecture

<img width="1000" alt="image" src='fig/overallV3.png'>

PixelLM features a streamlined architecture, comprising four main parts: i) a pretrained CLIP-ViT vision encoder 
 which aligns with text, ii) a large language model, iii) a lightweight pixel decoder 
 and iv) a segmentation codebook. PixelLM processes image and query text, yielding interleaved text description and corresponding masks for varied target. At the core of PixelLM is the novel lightweight decoder and the holistic segmentation codebook. The codebook contains learnable tokens which encode contexts and knowledge pertinent to targets referencing at different visual scales. The pixel decoder then produces target masks based on the hidden embeddings from the codebook tokens in conjunction with image features. Thanks to this design, PixelLM can generate high-quality masks without external segmentation models, significantly boosting its efficiency. Furthermore, we propose a target refinement loss to enhance the model's capability of differentiating between multiple targets, thus further improving the mask quality.


 # MUSE dataset

<img width="1000" alt="image" src='fig/data_example.png'>

To facilitate model training and evaluation in this area of research, we develop MUSE, the first comprehensive multi-target reasoning segmentation dataset. MUSE stands out with its open-set concepts, detailed object descriptions, complex multi-target question-answer pairs, and instance-level mask annotations. Specifically, we feed all the instance category names and corresponding bounding box coordinates in the image to GPT-4V. Using carefully crafted prompts, GPT-4V autonomously selects instances to construct question-answer pairs relevant to the image content. The left panel of the figure above illustrates the prompt employed in our GPT-4V data generation pipeline. The right panel showcases an example of the generated data.

The dataset can be downloaded from this [link](https://drive.google.com/file/d/1uexi3WDKpHs6lupaLUl3TZROf2uC-YB5/view?usp=sharing)

## Installation
```
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

## Training
### Training Data Preparation
Except for our MUSE data, other training data and data files are composed in the same way as [LISA](https://github.com/dvlab-research/LISA/tree/main?tab=readme-ov-file#training). You should also add COCO train2017 and COCO val 2017 under the refer_seg path

Download MUSE data from the above link and organize it as follows:
```
├── dataset
│   ├── ade20k
│   │   ├── annotations
│   │   └── images
│   ├── coco
│   │   └── train2017
│   │       ├── 000000000009.jpg
│   │       └── ...
│   ├── cocostuff
│   │   └── train2017
│   │       ├── 000000000009.png
│   │       └── ...
│   ├── llava_dataset
│   │   └── llava_instruct_150k.json
│   ├── mapillary
│   │   ├── config_v2.0.json
│   │   ├── testing
│   │   ├── training
│   │   └── validation
│   ├── reason_seg
│   │   └── ReasonSeg
│   │       ├── train
│   │       ├── val
│   │       └── explanatory
│   ├── refer_seg
│   │   ├── images
│   │   |   ├── saiapr_tc-12 
│   │   |   └── mscoco
│   │   |       └── images
│   │   |           ├── train2014
│   │   |           ├── train2017
│   │   |           └── val2017
│   │   ├── refclef
│   │   ├── refcoco
│   │   ├── refcoco+
│   │   └── refcocog
│   ├── vlpart
│   │   ├── paco
│   │   │   └── annotations
│   │   └── pascal_part
│   │       ├── train.json
│   │       └── VOCdevkit
│   └── muse
│       ├── muse_train.json
│       ├── muse_val.json
│       ├── muse_test_less.json
│       └── muse_test_many.json

```

### Pre-trained weights

#### LLaVA

Our training process requires first loading LLaVA's pre-trained weights. For PixelLM-7B, we use `LLaVA-Lightning-7B-v1-1`, and for PixelLM-13B, we use `liuhaotian/llava-llama-2-13b-chat-lightning-preview`. 

<!-- ### Support for SAM

PixelLM itself does not use SAM, but we have retained support for SAM. If you want to use SAM as a decoder for segmentation masks, please download SAM's weights. -->

### Training
```
deepspeed --master_port=24999 train_ds.py \
  --version="PATH_TO_LLaVA" \
  --dataset_dir='./dataset' \
  --dataset="sem_seg||refer_seg||vqa||multi_reason_seg" \
  --sample_rates="2,9,2,4" \
  --exp_name="pixellm-7b" \
  --vision-tower='openai/clip-vit-large-patch14-336' \
  --seg_token_num=3 \
  --num_classes_per_question=3 \
  --batch_size=2 \
  --pad_train_clip_images \
  --preprocessor_config='./configs/preprocessor_448.json' \
  --resize_vision_tower \
  --resize_vision_tower_size=448 \
  --vision_tower_for_mask \
  --use_expand_question_list \
  --image_feature_scale_num=2 \
  --separate_mm_projector \

```
When training is finished, to get the full model weight:
```
cd ./runs/pixellm-7b/ckpt_model && python zero_to_fp32.py . ../pytorch_model.bin
```

### Merge LoRA Weight
Merge the LoRA weights of `pytorch_model.bin`, save the resulting model into your desired path in the Hugging Face format:
```
CUDA_VISIBLE_DEVICES="" python merge_lora_weights_and_save_hf_model.py \
  --version="PATH_TO_LLaVA" \
  --weight="PATH_TO_pytorch_model.bin" \
  --save_path="PATH_TO_SAVED_MODEL"
```

## Inference 

Use `chat.py` to chat with [PixelLM-7B](https://huggingface.co/maverickrzw/PixelLM-7B/tree/main/hf_model) or [PixelLM-13B](https://huggingface.co/maverickrzw/PixelLM-13B/tree/main/hf_model)

```
python3 ./chat.py --version="./runs/PixeLM-13B/hf_model" --precision='bf16' --seg_token_num=3  \
--pad_train_clip_images \
--preprocessor_config='./configs/preprocessor_448.json' \
 --resize_vision_tower \
--resize_vision_tower_size=448 \
--vision-tower='openai/clip-vit-large-patch14-336' \
--vision_tower_for_mask \
--image_feature_scale_num=2 \
--separate_mm_projector
```

## Dataset

Each dict in the json file contains these keys: 
```
- "questions": text questions.
- "text_answers": textual answer to the question, in which the object instance involved is followed by a {seg} symbol.
- "answers": instance annotations contained in each answer.

```
A small number of question and answer pairs do not contain the text_answer key. Instead, the text answer is composed of the description of each object instance in the answer. The data loading file will load the data according to different situations.


## Citation 
If you find this project useful in your research, please consider citing:

```
@article{ren2023pixellm,
  title={PixelLM: Pixel Reasoning with Large Multimodal Model},
  author={Zhongwei Ren, Zhicheng Huang, Yunchao Wei, Yao Zhao, Dongmei Fu, Jiashi Feng, Xiaojie Jin},
  journal={arXiv preprint arXiv:2312.02228},
  year={2023}
}
```
## Acknowledgement
-  This work is built upon the [LLaVA](https://github.com/haotian-liu/LLaVA) and [LISA](https://github.com/dvlab-research/LISA?tab=readme-ov-file#dataset). 
