import mindspore as ms
import numpy as np
from mindspore import load_checkpoint
from infi_ms.skip import InFiSkip

# 加载转换后的模型
net = InFiSkip("image", (3, 224, 224), 128, 0.5, 32)  # 加载计算图
load_checkpoint("local_ms_model.ckpt", net)  # 加载权重

# 导出 ONNX
input_data = ms.Tensor(np.random.rand(1, 3, 224, 224), dtype=ms.float32)
ms.export(net, input_data, file_name="infi_best.onnx", file_format="ONNX")
