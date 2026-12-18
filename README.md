# Power Insulator Defect Recognition Based on a Frequency-Domain Wavelet Stem and Inner-CIoU Loss

This repository provides the source code and trained weights for v26, the insulator defect detector described in the manuscript.

## Paper overview

A broken disc may be visible in a UAV inspection image even when its boundary is difficult to locate. Changes in contrast and compression can also obscure the damaged region on an insulator affected by flashover. We study recognition and localization of these defects using visible-light RGB images subjected to controlled combinations of Gaussian blur, Gaussian noise, brightness and contrast changes, downsampling, and JPEG compression. The proposed detector builds on YOLOv8s and modifies its input features and its training loss for bounding-box regression.

## Detection examples

These two examples show v26 predictions on synthetically degraded test images. The labels show the predicted defect class and confidence score. Predictions are displayed at a confidence threshold of 0.50.

### 1

![v26 detection of a broken insulator disc](assets/1.jpg)

### 2

![v26 detection of flashover damage](assets/2.jpg)

## Data

The manuscript dataset contains 3,200 images with YOLO-format bounding-box annotations: 2,240 training images, 640 validation images, and 320 test images. Its four classes are *Broken*, *Flashover damage*, *No issues*, and *String*.

We will release the complete dataset and annotations on Roboflow Universe in the future.

## Model architecture

**db4 wavelet stem.** The stem replaces the first convolutional layer of YOLOv8s. Fixed filters decompose each RGB channel into four subbands (LL, LH, HL, and HH). A learnable convolution fuses the concatenated subbands, and squeeze-and-excitation attention weights the resulting feature channels.

**Inner-CIoU loss.** During training, the overlap term is computed on auxiliary boxes centered on the original predicted and ground-truth boxes, with their widths and heights scaled by 0.75. Center distance and aspect ratio are calculated from the original boxes.

## Experimental settings

The training script initializes v26 from its model configuration and uses AdamW with an initial learning rate of 0.001. Training runs for 200 epochs with a batch size of 16 and an input size of 768 × 768 pixels. [Model configuration](code/yolov8s-wavelet.yaml) · [Training script](code/train_db4_inneriou_mosaic50.py)

## Code and weights

[Source code](code/) · [Download the trained v26 weights (.pt)](https://github.com/linezy520/yolov8/releases/download/v26-revalidation/v26_best.pt)

Set `path` in the [dataset configuration](data/data.yaml) to your local dataset directory. Run the commands below from the repository root, with the downloaded weights in that directory.

```bash
python -m pip install -r requirements.txt
python code/train_db4_inneriou_mosaic50.py --data data/data.yaml --device 0
python code/evaluate.py --weights v26_best.pt --data data/data.yaml --device 0
```

The evaluation script reads the test split specified in the dataset configuration. Evaluating the manuscript's test split requires its 320 test images and their labels.
