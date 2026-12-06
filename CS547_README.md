# CS547 Project: PixelLM Evaluation on MMR

### Objective

Evaluate the pretrained PixelLM-7B model on the MMR validation dataset without fine-tuning. This experiment evaluates PixelLM on a dataset not used in the original experiment.

The evaluation reports:
- **gIoU:** Average per-instance intersection over union.
- **cIoU:** Global intersection over union across evaluated masks.

No MMR training is performed for this experiment.

## 1. Hardware Requirements

Run the evaluation on a Linux machine with:
- A compatible NVIDIA GPU with sufficient VRAM for PixelLM-7B.
- CUDA-compatible PyTorch.
- Enough system RAM and disk space for the model checkpoint and dataset.

The PixelLM-7B checkpoint contains approximately 13.76 GB of model weight shards. Actual GPU memory requirements are higher than the checkpoint size.

The evaluation script requires CUDA and will stop if CUDA is unavailable. A CPU-only installation is not supported.

## 2. Create the Environment

Use Python 3.10:

conda create -n pixellm python=3.10 -y
conda activate pixellm

Install PyTorch 2.0.1 with CUDA 11.7 and matching torchvision:

pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117

Install build tools:

pip install "setuptools<70.0.0" wheel
pip install -U openmim

Install the project dependencies:

pip install -r requirements.txt

pip install -U openmim
mim install mmcv

The requirements file specifies MMCV 2.0.0 using the CUDA 11.7 / PyTorch 2.0 wheel index.

If MMCV installation fails, consult the official OpenMMLab installation instructions:

https://mmcv.readthedocs.io/en/latest/get_started/installation.html

Verify CUDA availability:

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"

### Windows-specific dependency adjustments
When installing the dependencies on Windows, some packages may be missing or have compatibility issues.

The following additional packages were installed successfully during Windows testing:

pip install accelerate==0.21.0

pip install scipy

pip install scikit-image

The Accelerate version is pinned because the newer installed version caused an import error involving huggingface_hub and PEFT.

The scikit-image installation may upgrade Pillow to a version incompatible with Gradio 3.39.0. Check the installed dependencies using:

pip check

If Pillow compatibility becomes an issue, install a compatible version:

pip install pillow==9.4.0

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

The MMR JSON annotations reference images from the COCO dataset. Instead of downloading the entire COCO image collection, this project includes `download_mmr_images.py`, which automatically downloads only the images referenced in the MMR validation annotations.

First, make sure the validation annotation file is located at:

MMR dataset/MMR_val.json

### Download the MMR validation images
The MMR JSON annotations reference images from the COCO dataset. Instead of downloading the entire COCO image collection, this project includes download_mmr_images.py, which automatically downloads only the images referenced in the MMR validation annotations.

First, make sure the validation annotation file is located at:

MMR dataset/MMR_val.json

### Linux instructions
Install wget if it is not already installed:

sudo apt install wget

From the root of the PixelLM repository, run:

python download_mmr_images_linux.py

### Windows instructions
Windows does not include the Linux wget utility by default. The original download script uses subprocess to execute wget, so it will fail if wget is not installed.

Instead of installing wget, use Python's built-in functionality to download the images.

From the root of the PixelLM repository, run:

python download_mmr_images_windows.py

The script:

1. Reads image filenames and download URLs from `MMR_val.json`.
2. Downloads the required validation images.
3. Creates the necessary directories automatically.
4. Skips images that have already been downloaded.
5. Reports download progress and any failed downloads.

The images are automatically saved in:

dataset/refer_seg/images/mscoco/images/train2017/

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

python eval_mmr_windows.py \
    --version ./runs/PixelLM-7B/hf_model \
    --dataset_dir ./dataset \
    --output_dir ./mmr_eval_results \
    --precision fp16 \
    --workers 0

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