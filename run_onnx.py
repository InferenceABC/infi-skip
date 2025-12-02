import os
import tf2onnx
import onnxruntime as ort
import time
import numpy as np
import tensorflow as tf
from data.data_loder import build_single_text

os.environ["CUDA_VISIBLE_DEVICES"] = '-1'

EPOCH = 15
FILTERS = 16
DNESE = 512
modality = "image"
shape = (None, 224, 224, 3)
name = f"img_{EPOCH}_{FILTERS}_{DNESE}"
onnx_path = f"weights/{modality}/onnx/{name}.onnx"

model = tf.keras.models.load_model(f"weights/{modality}/{name}.h5")
tf2onnx.convert.from_keras(
    model,
    input_signature=[tf.TensorSpec(shape=shape, dtype=tf.float32)],
    output_path=onnx_path
)

ort_session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider'])

input_name = ort_session.get_inputs()[0].name
data = build_single_text("All or nothing.")
img_numpy = data
input_data = img_numpy.astype(np.float32)

num_runs = 50
ort_session.run(None, {input_name: input_data})

latencies = []
for i in range(num_runs):
    start = time.perf_counter()
    output = ort_session.run(None, {input_name: input_data})[0]
    latency = (time.perf_counter() - start) * 1000  # 转换为毫秒
    latencies.append(latency)

avg_latency = np.mean(latencies)
median_latency = np.median(latencies)
min_latency = min(latencies)
max_latency = max(latencies)

print(f"Average Latency: {avg_latency:.2f} ms")
print(f"Median Latency: {median_latency:.2f} ms")
print(f"Min Latency: {min_latency:.2f} ms")
print(f"Max Latency: {max_latency:.2f} ms")
