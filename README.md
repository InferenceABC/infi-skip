# README

## Installation

This repository is based on [yuanmu97/InFi: InFi is a library for building input filters for resource-efficient inference.](https://github.com/yuanmu97/InFi) and has expanded the infi-skip part: 
- normalized API
- added video and text modalities (original modalities: image and audio)
- provide model conversion for deployment on Huawei mobile phones



Folder structure：

```Python
infi/
├── data/
│   ├── data_loder.py         # Data loading and processing
│   ├── list_test_img.txt     # Training data list and labels
│   └── list_train_img.txt    # Test data list and labels
├── infi_tf/
│   ├── modality_nn.py        # Multimodal feature extraction network
│   └── skip.py               # Infi-skip network
├── weights/
│   ├── image/
│   │   ├── onnx/             # Weights of onnx
│   │   └── img_15_16_512.h5
│   ├── to_ms.py              # Converting to the MS format
│   └── to_onnx.py            # Performance testing
└── infer.py                  # Main
```

Note: 

- The text modality uses CSV files, including the text data itself and labels.

- The original training data involves laboratory privacy and is not made public.

- Candidate model used:

  | Person detection                                             | face recognition                                             | object recognition                                           | OCR recognition                                              | scene recognition                                            |
  | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
  | [MTCNN](https://www.modelscope.cn/models/chenbailin/MTCNN/files) | [arcface](https://www.modelscope.cn/models/iic/cv_ir50_face-recognition_arcface/files) | [yolo-v12](https://www.modelscope.cn/models/yolo_master/YOLO12/files) | [CRAFT](https://paddlepaddle.github.io/PaddleOCR/latest/model/index.html) | [yolo-v8](https://huggingface.co/keremberke/yolov8m-scene-classification) |



## Simple usage

Inference

```Plain
python infer.py --modality image --infer (data name) --name (weight name)
exp:
python infer.py --modality image --infer data/1.jpg --name img
```



Training / Updating / Candidate model update:

```Python
python infer.py --train / # choosable: --update, --update_model
# Training settings
--modality / # default: image, choosable: audio, video, text
--epoch / # default:15
--filters / # default:16
--dense / # default:512
# name of the model
--name / # default:infi
--old_name / # default:infi
# data positions
--train_file / # default:./data/list_train_img.txt
--test_file / # default:./data/list_test_img.txt
--data_position / # default:./data/pictures

exp:
python infer.py --train --modality image --train_file ./data/list_train_img.txt --test_file ./data/list_test_img.txt --data_position ./data/pictures --epoch 1 --filters 16 --dense 512 --name img
```



Test the efficiency of multiple rounds of operation: `run_onnx.py`

```Python
# set test model name
EPOCH = 15
FILTERS = 16
DNESE = 512
modality = "image"
shape = (None, 224, 224, 3)
name = f"img_{EPOCH}_{FILTERS}_{DNESE}"
onnx_path = f"weights/{modality}/onnx/{name}.onnx"
model = tf.keras.models.load_model(f"weights/{modality}/{name}.h5")
...
# set samples number
num_runs = 50
```

