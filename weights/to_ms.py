import tensorflow as tf
import numpy as np
import mindspore as ms
from mindspore import Tensor, Parameter, save_checkpoint
from infi_ms import InFiSkip

# 1. 加载 TensorFlow 模型
tf_model = tf.keras.models.load_model('D:\code\HW\infi\weights\image\img_15_16_1024.h5')

# 2. 在 MindSpore 中构建相同结构的模型 (需确保结构一致)
ms_model = InFiSkip(modality="image", input_shape=(3, 224, 224), n_dense=1024, dropout=0.5, n_filters=16)

# 3. 收集 TensorFlow 权重信息
tf_weights_dict = {}
for layer in tf_model.layers:
    if layer.weights:
        weights = layer.get_weights()
        layer_name = layer.name.replace('/', '_')  # 处理特殊字符
        tf_weights_dict[layer_name] = weights
        print(f"TF Layer: {layer_name}, Weights: {[w.shape for w in weights]}")

# 4. 收集 MindSpore 参数信息
print("\nMindSpore Parameters:")
ms_param_dict = {}
for name, param in ms_model.parameters_and_names():
    print(f"MS Param: {name}, Shape: {param.shape}")
    ms_param_dict[name] = param  # 保存原始参数

# 5. 创建权重映射字典 - 需要根据实际模型结构调整
# 这是关键部分：需要手动创建映射关系
weight_mapping = {
    # 示例映射 - 需要根据您的实际模型结构修改
    'modality_nn.conv_res1.conv_step1.conv.weight': ('conv2d', 0, 'conv'),
    'modality_nn.conv_res1.conv_step1.conv.bias': ('conv2d', 1, 'bias'),
    'modality_nn.conv_res1.conv_step1.ln.gamma': ('layer_normalization', 0, 'gamma'),
    'modality_nn.conv_res1.conv_step1.ln.beta': ('layer_normalization', 1, 'beta'),
    'modality_nn.conv_res1.conv_step2.conv.weight': ('conv2d_1', 0, 'conv'),
    'modality_nn.conv_res1.conv_step2.conv.bias': ('conv2d_1', 1, 'bias'),
    'modality_nn.conv_res1.conv_step2.ln.gamma': ('layer_normalization_1', 0, 'gamma'),
    'modality_nn.conv_res1.conv_step2.ln.beta': ('layer_normalization_1', 1, 'beta'),
    'modality_nn.conv_res1.conv_step3.conv.weight': ('conv2d_2', 0, 'conv'),
    'modality_nn.conv_res1.conv_step3.conv.bias': ('conv2d_2', 1, 'bias'),
    'modality_nn.conv_res1.conv_step3.ln.gamma': ('layer_normalization_2', 0, 'gamma'),
    'modality_nn.conv_res1.conv_step3.ln.beta': ('layer_normalization_2', 1, 'beta'),
    'clf.dense.weight': ('dense', 0, 'dense'),
    'clf.dense.bias': ('dense', 1, 'bias'),
    'clf.dense2.weight': ('dense_1', 0, 'dense'),
    'clf.dense2.bias': ('dense_1', 1, 'bias'),
    # 添加更多映射...
}

# 6. 转换并加载权重
converted_params = {}
for ms_name, (tf_layer, idx, weight_type) in weight_mapping.items():
    if tf_layer in tf_weights_dict:
        tf_weight = tf_weights_dict[tf_layer][idx]

        # 根据权重类型进行转换
        if weight_type == 'conv':
            # 卷积核: [H, W, in, out] -> [out, in, H, W]
            weight_data = np.transpose(tf_weight, (3, 2, 0, 1))
            converted_params[ms_name] = Parameter(Tensor(weight_data, dtype=ms.float32))

        elif weight_type == 'dense':
            # 全连接层: [in, out] -> [out, in]
            weight_data = np.transpose(tf_weight)
            converted_params[ms_name] = Parameter(Tensor(weight_data, dtype=ms.float32))

        elif weight_type in ['gamma', 'beta', 'bias']:
            converted_params[ms_name] = Parameter(Tensor(tf_weight, dtype=ms.float32))

        print(f"Mapped: {tf_layer} -> {ms_name}")
    else:
        print(f"Warning: TF layer {tf_layer} not found for {ms_name}")

# 7. 加载转换后的权重
ms.load_param_into_net(ms_model, converted_params)

# 8. 保存检查点
param_list = []
for name, param in ms_model.parameters_and_names():
    # 只保存转换后的参数，未转换的保留原值
    if name in converted_params:
        param_list.append({'name': name, 'data': converted_params[name]})
    else:
        param_list.append({'name': name, 'data': param})

save_checkpoint(param_list, 'model_16_1024.ckpt')
# save_checkpoint(param_list, 'converted_model.ckpt')
print(f"Saved checkpoint with {len(param_list)} parameters")

# 9. 验证模型
dummy_input = Tensor(np.ones([1, 3, 224, 224]), ms.float32)
output = ms_model(dummy_input)
print("Model output shape:", output.shape)

ms.export(ms_model, dummy_input, file_name='infi_0820_16_1024', file_format='MINDIR')
