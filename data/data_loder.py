import numpy as np
import tensorflow as tf
import os


def load_and_preprocess_image(img_path):
    img_height = 224
    img_width = 224

    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img)
    img = tf.image.resize(img, [img_height, img_width])
    img /= 255.0
    return img


def build_labeled_image(list_path, root_path="/", get_label=False):
    if get_label:
        img_path_list = list()
        y = list()
        with open(list_path, "r") as fin:
            for line in fin.readlines():
                tmp = line.strip().split(',')
                p = os.path.join(root_path, tmp[0])
                img_path_list.append(p)
                tmp[1:] = [float(x) for x in tmp[1:]]
                y.append(tmp[1:])
        n_label = len(y[0])
        path_ds = tf.data.Dataset.from_tensor_slices(img_path_list)
        img_ds = path_ds.map(load_and_preprocess_image)
        y_ds = tf.data.Dataset.from_tensor_slices(y)
        return tf.data.Dataset.zip((img_ds, y_ds)), n_label
    else:
        img_path_list = list()
        with open(list_path, "r") as fin:
            for line in fin.readlines():
                tmp = line.strip().split(',')
                p = os.path.join(root_path, tmp[0])
                img_path_list.append(p)

        path_ds = tf.data.Dataset.from_tensor_slices(img_path_list)
        img_ds = path_ds.map(load_and_preprocess_image)
        return img_ds


def build_single_image(img_path):
    img_height = 224
    img_width = 224
    img_raw = tf.io.read_file(img_path)
    img_tensor = tf.image.decode_image(img_raw, channels=3)
    img_tensor = np.expand_dims(img_tensor, axis=0)
    img_tensor = tf.image.resize(img_tensor, [img_height, img_width])
    img_tensor /= 255.0
    return img_tensor


def find_max_f(l1, l2, threshold):
    valid_l1 = [a for a, b in zip(l1, l2) if b >= threshold]

    if not valid_l1:
        return None

    return max(valid_l1)


def build_frame_dataset(list_path, root_path="/", get_label=False, start=None, n=None):
    if get_label:
        img_path_list = list()
        y = list()
        with open(list_path, "r") as fin:
            for line in fin.readlines():
                tmp = line.strip().split(',')
                p = os.path.join(root_path, tmp[0])
                img_path_list.append(p)
                tmp[1:] = [float(x) for x in tmp[1:]]
                y.append(tmp[1:])
        n_label = len(y[0])
        path_ds = tf.data.Dataset.from_tensor_slices(img_path_list)
        img_ds = path_ds.map(load_and_preprocess_image)
        y_ds = tf.data.Dataset.from_tensor_slices(y)
        return tf.data.Dataset.zip((img_ds, y_ds)), n_label
    else:
        img_path_list = list()
        with open(list_path, "r") as fin:
            for line in fin.readlines():
                tmp = line.strip().split(',')
                p = os.path.join(root_path, tmp[0])
                img_path_list.append(p)

        path_ds = tf.data.Dataset.from_tensor_slices(img_path_list)
        img_ds = path_ds.map(load_and_preprocess_image)
        return img_ds


def build_single_frame(img):
    img_height = 224
    img_width = 224
    img_tensor = tf.image.resize(img, [img_height, img_width])
    img_tensor = img_tensor / 255.0
    img_tensor = np.expand_dims(img_tensor, axis=0)
    return img_tensor


def load_wavspec(wav_path):
    wav_path = wav_path.numpy().decode('utf-8')

    audio_binary = tf.io.read_file(wav_path)
    wav, _ = tf.audio.decode_wav(audio_binary, desired_channels=1)
    # wav, _ = tf.audio.decode_wav(audio_binary)
    wav = tf.squeeze(wav, axis=-1)  # shape: [samples]

    # STFT 转换
    stft = tf.signal.stft(wav, frame_length=255, frame_step=128, fft_length=256)
    spec = tf.abs(stft)  # shape: [num_frames, fft_unique_frequencies]
    spec = tf.expand_dims(spec, axis=-1)  # shape: [num_frames, fft_unique_frequencies, 1]
    spec = tf.image.resize(spec, [500, 129])  # resize to [500, 129, 1]
    return spec


def build_labeled_audio(list_path, root_path="/", get_label=False):
    def py_func_warpper(wav_path):
        # 使用 tf.py_function 加载并转换 wav
        output = tf.py_function(load_wavspec, [wav_path], tf.float32)
        output.set_shape((500, 129, 1))  # 设置 shape
        return output

    if get_label:
        wav_path_list = []
        label_d = []

        with open(list_path, "r") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                wav_path = os.path.join(root_path, parts[0])
                wav_path_list.append(wav_path)
                label_d.append([float(x) for x in parts[1:]])

        path_ds = tf.data.Dataset.from_tensor_slices(wav_path_list)
        spec_ds = path_ds.map(py_func_warpper, num_parallel_calls=tf.data.AUTOTUNE)
        label_ds = tf.data.Dataset.from_tensor_slices(label_d)
        ds = tf.data.Dataset.zip((spec_ds, label_ds))
        return ds, len(label_d[0])

    else:
        wav_path_list = []
        with open(list_path, "r") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                wav_path = os.path.join(root_path, parts[0])
                wav_path_list.append(wav_path)

        path_ds = tf.data.Dataset.from_tensor_slices(wav_path_list)
        spec_ds = path_ds.map(py_func_warpper, num_parallel_calls=tf.data.AUTOTUNE)
        return spec_ds


def build_single_audio(wav_path):
    audio_binary = tf.io.read_file(wav_path)
    wav, _ = tf.audio.decode_wav(audio_binary, desired_channels=1)
    # wav, _ = tf.audio.decode_wav(audio_binary)
    wav = tf.squeeze(wav, axis=-1)  # shape: [samples]

    stft = tf.signal.stft(wav, frame_length=255, frame_step=128, fft_length=256)
    spec = tf.abs(stft)  # shape: [num_frames, fft_unique_frequencies]
    spec = tf.expand_dims(spec, axis=-1)  # shape: [num_frames, fft_unique_frequencies, 1]
    spec = tf.image.resize(spec, [500, 129])  # resize to [500, 129, 1]
    spec = tf.expand_dims(spec, axis=0)
    return spec


import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib


def build_labeled_text(csv_path, max_len=100, max_vocab=20000, get_label=False):
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(csv_path, encoding='gbk')
        except:
            df = pd.read_csv(csv_path, encoding='latin1')

    text_column = df.columns[0]
    texts = df[text_column].astype(str).tolist()

    label_columns = df.columns[1:]
    labels_df = df[label_columns]
    labels = labels_df.values

    tokenizer = Tokenizer(num_words=max_vocab)
    tokenizer.fit_on_texts(texts)
    joblib.dump(tokenizer, 'data/tokenizer.joblib')
    sequences = tokenizer.texts_to_sequences(texts)
    sequences = pad_sequences(sequences, maxlen=max_len, padding='post')

    text_ds = tf.data.Dataset.from_tensor_slices(sequences)
    label_ds = tf.data.Dataset.from_tensor_slices(labels)
    ds = tf.data.Dataset.zip((text_ds, label_ds))

    if get_label:
        return ds, tokenizer.num_words if tokenizer.num_words < max_vocab else max_vocab
    else:
        return text_ds


def build_single_text(data, max_len=100):
    # global tokenizer
    tokenizer = joblib.load('data/tokenizer.joblib')
    sequence = tokenizer.texts_to_sequences([data])
    padded_sequence = pad_sequences(sequence, maxlen=max_len, padding='post')
    return padded_sequence
