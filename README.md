# Power Insulator Defect Recognition Based on a Frequency-Domain Wavelet Stem and Inner-CIoU Loss

This project investigates power insulator defect detection under synthetic compound image degradation, motivated by the image-quality variations encountered in UAV-based transmission-line inspection. The experiments use Gaussian blur, Gaussian noise, brightness and contrast perturbations, downsampling, and JPEG compression to study detection performance under controlled degradation conditions.

The proposed method builds on YOLOv8s and combines a frequency-domain wavelet stem with Inner-CIoU bounding-box regression loss. The db4 stem applies fixed wavelet filters to the input image and retains all four subbands, LL, LH, HL, and HH. These subbands are concatenated and processed by a learnable convolutional fusion module and squeeze-and-excitation channel attention. Inner-CIoU uses auxiliary boxes scaled about their centers to modify the overlap term during training, while retaining the original-box geometry for the center-distance and aspect-ratio terms.

This repository provides the v26 implementation and **45 annotated sample images**. The code includes the wavelet stem, regression loss, model configuration, training script, and evaluation script. The samples illustrate the four detection classes and the YOLO bounding-box annotation format. The experiments assess the method on synthetic degradation. Validation on naturally degraded field images remains future work.

## Dataset used in the manuscript and samples shared here

| Image count | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Dataset used in the manuscript | 2,240 | 640 | 320 | **3,200** |
| Annotated sample images in this repository | 36 | 9 | 0 | **45** |

The manuscript uses 3,200 images in total, comprising 2,240 training images, 640 validation images, and 320 test images. The 45 sample images shared here come from the training and validation sets and illustrate image appearance, class labels, and annotation format.

**Correction to the earlier upload.** We mistakenly uploaded an incorrect version of the public sample images. We have replaced those files with the intended sample set and corrected the dataset description above. We apologize for the confusion.

## Repository contents

- [Annotated image samples](insulator_subset/) — visible-light RGB images with synthetic degradation and YOLO-format bounding boxes. The four class IDs are 0 Broken, 1 Flashover damage, 2 No issues and 3 String.
- [v26 source code](code/) — training and evaluation scripts for YOLOv8s with a db4 wavelet stem and Inner-CIoU regression loss.

## Method implementation

- **db4 wavelet stem.** Fixed eight-tap decomposition filters operate on each RGB channel. All four subbands are concatenated along the channel dimension, followed by a 3 × 3 convolution, batch normalization, SiLU activation, and squeeze-and-excitation attention. The stem contains 4,032 trainable parameters in its fusion and attention operations.
- **Inner-CIoU loss.** Auxiliary boxes use a scale factor of 0.75. The overlap term is computed from the scaled boxes, and the distance and aspect-ratio terms use the original-box geometry. The loss is evaluated during training.
- **Training and evaluation scripts.** The training script constructs the detector from its YAML configuration and installs the wavelet stem and regression loss through a custom trainer. The evaluation script loads model weights and computes detection metrics on the test set specified in the dataset configuration.

