import argparse
import os
import sys
import time

import cv2
import pandas as pd

sys.path.append("..")
os.environ["CUDA_VISIBLE_DEVICES"] = '-1'  # disable GPU
from data.data_loder import build_labeled_image, build_single_image, build_labeled_audio, \
    build_single_audio, build_frame_dataset, build_single_frame, find_max_f, build_labeled_text, build_single_text
from infi_tf import build_infi_skip, train_infi_skip, load_infi_skip, eval_skip, update_infi_skip
import numpy as np


def train_img_skip(train_file, train_dir, test_file=None, test_dir=None, weight_name="img",
                   weight_path="weights/image/", epoch=15, learning_rate=0.001, n_dense=200, n_layers=2, n_filters=32):
    d_train, n_models = build_labeled_image(list_path=train_file, root_path=train_dir, get_label=True)
    print(f"use {n_models} labels")

    d_test = None
    if test_file is not None:
        d_test, _ = build_labeled_image(list_path=test_file, root_path=test_dir, get_label=True)

    infi = build_infi_skip(modality="image", n_dense=n_dense, n_layers=n_layers, n_filters=n_filters,
                           n_models=n_models)

    res = train_infi_skip(infi_skip=infi, train_data=d_train, val_data=d_test,
                          freeze_ratio=0.0, learning_rate=learning_rate, batch_size=32, epochs=epoch,
                          weight_dir=weight_path, pre=weight_name)
    best_val_acc = max(res.history['val_binary_accuracy'])
    print(best_val_acc)


def update_infi(old_weight_name, weight_name="update_skip", epoch=5, learning_rate=0.005,
                train_file=None, train_dir=None, test_file=None, test_dir=None, modality="image"):
    old_weight_dir = weight_dir = f"weights/{modality}/"
    weight_path = old_weight_dir + old_weight_name + ".h5"
    d_train = d_test = n_models = None
    if modality == "image":
        d_train, n_models = build_labeled_image(list_path=train_file, root_path=train_dir, get_label=True)
        d_test = None
        if test_file is not None:
            d_test, _ = build_labeled_image(list_path=test_file, root_path=test_dir, get_label=True)
    elif modality == "audio":
        d_train, n_models = build_labeled_audio(list_path=train_file, root_path=train_dir, get_label=True)
        d_test = None
        if test_file is not None:
            d_test, _ = build_labeled_audio(list_path=test_file, root_path=test_dir, get_label=True)
    elif modality == "video":
        d_train, n_models = build_labeled_audio(list_path=train_file, root_path=train_dir, get_label=True)
        d_test = None
        if test_file is not None:
            d_test, _ = build_labeled_audio(list_path=test_file, root_path=test_dir, get_label=True)
    print(f"use {n_models} labels")

    infi = load_infi_skip(weight_path)
    train_infi_skip(infi_skip=infi, train_data=d_train, val_data=d_test,
                    freeze_ratio=0.5, learning_rate=learning_rate, batch_size=32, epochs=epoch,
                    weight_dir=weight_dir, pre=weight_name)


def update_model(old_weight_name, weight_name="update_skip", epoch=5, learning_rate=0.005,
                 train_file=None, train_dir=None, test_file=None, test_dir=None, modality="image"):
    old_weight_dir = weight_dir = f"weights/{modality}/"
    weight_path = old_weight_dir + old_weight_name + ".h5"
    d_train = d_test = n_models = None
    if modality == "image":
        d_train, n_models = build_labeled_image(list_path=train_file, root_path=train_dir, get_label=True)
        d_test = None
        if test_file is not None:
            d_test, _ = build_labeled_image(list_path=test_file, root_path=test_dir, get_label=True)
    elif modality == "audio":
        d_train, n_models = build_labeled_audio(list_path=train_file, root_path=train_dir, get_label=True)
        d_test = None
        if test_file is not None:
            d_test, _ = build_labeled_audio(list_path=test_file, root_path=test_dir, get_label=True)
    elif modality == "video":
        d_train, n_models = build_frame_dataset(list_path=train_file, root_path=train_dir, get_label=True)
        d_test = None
        if test_file is not None:
            d_test, _ = build_frame_dataset(list_path=test_file, root_path=test_dir, get_label=True)

    update_infi_skip(weight_path=weight_path, train_data=d_train, test_data=d_test, num=n_models,
                     pre=weight_name, weight_dir=weight_dir, epochs=epoch, learning_rate=learning_rate)


def evl_infi(data_file, data_dir=None, weight_name="", modality="image"):
    weight_path = f"weights/{modality}/"
    weight_path = weight_path + weight_name + ".h5"
    infi = load_infi_skip(weight_path)
    x_test = None
    if modality == "image":
        x_test = build_labeled_image(list_path=data_file, root_path=data_dir).batch(10)
    elif modality == "audio":
        x_test = build_labeled_audio(list_path=data_file, root_path=data_dir).batch(10)
    elif modality == "video":
        x_test = build_frame_dataset(list_path=data_file, root_path=data_dir).batch(10)
    elif modality == "text":
        x_test = build_labeled_text(csv_path=data_file).batch(10)
        y_pred = infi.predict(x_test)
        try:
            df = pd.read_csv(data_file, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(data_file, encoding='gbk')
            except:
                df = pd.read_csv(data_file, encoding='latin1')
        label_columns = df.columns[1:]  # 获取所有标签列
        labels_df = df[label_columns]
        y_true = labels_df.values
        set_threshold = 0.9
        for col in range(y_true.shape[1]):
            acc_list = []
            r_list = []
            TN = 1.0 - y_true[:, col].sum() / len(y_true)
            for threshold in np.arange(0., 1.01, 0.05):
                acc, r = eval_skip(y_true[:, col], y_pred[:, col], threshold)
                acc_list.append(acc)
                r_list.append(r)
            print("filterable rate: ", TN)
            print("filtered rate :", [round(num, 2) for num in r_list])
            print("label accuracy:", [round(num, 2) for num in acc_list])
            result = find_max_f(r_list, acc_list, set_threshold)
            print("when threshold is ", set_threshold, ", the max filtration rate is ", round(result, 2))
        return
    y_pred = infi.predict(x_test)

    y = list()
    with open(data_file, "r") as fin:
        for line in fin.readlines():
            tmp = line.strip().split(',')
            tmp[1:] = [float(x) for x in tmp[1:]]
            y.append(tmp[1:])
    y_true = np.array(y)

    set_threshold = 0.9
    for col in range(y_true.shape[1]):
        acc_list = []
        r_list = []
        TN = 1.0 - y_true[:, col].sum() / len(y_true)
        for threshold in np.arange(0., 1.01, 0.05):
            acc, r = eval_skip(y_true[:, col], y_pred[:, col], threshold)
            acc_list.append(acc)
            r_list.append(r)
        print("filterable rate: ", TN)
        print("filtered rate :", [round(num, 2) for num in r_list])
        print("label accuracy:", [round(num, 2) for num in acc_list])
        result = find_max_f(r_list, acc_list, set_threshold)
        print("when threshold is ", set_threshold, ", the max filtration rate is ", round(result, 2))


def infer_img_skip(data_path, weight_name="", weight_path="weights/image/"):
    weight_path = weight_path + weight_name + ".h5"
    infi = load_infi_skip(weight_path)
    x_test = build_single_image(data_path)
    y_pred = infi.predict(x_test)[0]
    print("predict result:", [round(float(num), 2) for num in y_pred])
    return y_pred


def train_audio_skip(train_file, train_dir, test_file=None, test_dir=None, weight_name="infi_skip",
                     epoch=10, learning_rate=0.001, n_dense=200, n_layers=2, n_filters=32):
    d_train, n_models = build_labeled_audio(list_path=train_file, root_path=train_dir, get_label=True)
    d_test, _ = build_labeled_audio(list_path=test_file, root_path=test_dir, get_label=True)

    infi = build_infi_skip(modality="audio", input_shape=(500, 129, 1), n_dense=n_dense, n_layers=n_layers,
                           n_filters=n_filters, n_models=n_models)
    res = train_infi_skip(infi_skip=infi, train_data=d_train, val_data=d_test,
                          freeze_ratio=0.0, learning_rate=learning_rate, batch_size=32, epochs=epoch,
                          weight_dir="weights/audio/", pre=weight_name)
    best_val_acc = max(res.history['val_binary_accuracy'])
    print(best_val_acc)


def infer_audio_skip(data_path, weight_name="", weight_path="weights/audio/"):
    weight_path = weight_path + weight_name + ".h5"
    infi = load_infi_skip(weight_path)
    x_test = build_single_audio(data_path)
    y_pred = infi.predict(x_test)[0]
    print("predict result:", [round(float(num), 2) for num in y_pred])
    return y_pred


def train_video_skip(train_file, train_dir, test_file=None, test_dir=None,
                     weight_name="video", n_dense=200, n_layers=2, n_filters=32, learning_rate=0.001, epoch=2):
    d_train, n_models = build_frame_dataset(list_path=train_file, root_path=train_dir, get_label=True)

    d_test = None
    if test_file is not None and test_dir is not None:
        d_test, _ = build_frame_dataset(list_path=test_file, root_path=test_dir, get_label=True)

    infi = build_infi_skip(modality="image", input_shape=(224, 224, 3), n_dense=n_dense, n_layers=n_layers,
                           n_filters=n_filters, n_models=n_models)
    # infi.summary()
    res = train_infi_skip(infi_skip=infi, train_data=d_train, learning_rate=learning_rate, batch_size=32,
                          epochs=epoch, val_data=d_test, weight_dir="weights/video/", pre=weight_name)

    best_val_acc = max(res.history['val_binary_accuracy'])
    print(best_val_acc)


def infer_video_skip(data_path, weight_name="", weight_path="weights/video/", frame_rate=1):
    weight_path = weight_path + weight_name + ".h5"
    infi = load_infi_skip(weight_path)
    vidcap = cv2.VideoCapture(data_path)
    success, image = vidcap.read()
    count = 0
    results = list()
    fps = vidcap.get(cv2.CAP_PROP_FPS)
    while success:
        if count % int(fps / frame_rate) == 0:
            x_test = build_single_frame(image)
            results.append(infi.predict(x_test)[0].tolist())
        success, image = vidcap.read()
        count += 1
    print(results)
    return results


def train_text_skip(train_file, test_file=None, weight_name="text_skip", epoch=10, learning_rate=0.001,
                    n_dense=200, n_layers=2, n_filters=32, max_len=100, max_vocab=20000, emb_len=128):
    d_train, vocab_size = build_labeled_text(train_file, max_len, max_vocab, get_label=True)

    if test_file:
        d_test, _ = build_labeled_text(test_file, max_len, max_vocab, get_label=True)
    else:
        full_data = d_train.shuffle(1000)
        train_size = int(0.8 * len(full_data))
        d_train = full_data.take(train_size)
        d_test = full_data.skip(train_size)

    infi = build_infi_skip(modality="text", input_shape=(max_len,), n_dense=n_dense, n_layers=n_layers,
                           n_filters=n_filters, n_models=2, vocab_size=vocab_size, emb_len=emb_len)
    res = train_infi_skip(infi_skip=infi, train_data=d_train, learning_rate=learning_rate, batch_size=32,
                          epochs=epoch, val_data=d_test, weight_dir="weights/text/", pre=weight_name)

    best_val_acc = max(res.history['val_binary_accuracy'])
    print(f"Best validation accuracy: {best_val_acc:.4f}")


def infer_text_skip(data, weight_name="", weight_path="weights/text/"):
    weight_path = weight_path + weight_name + ".h5"
    infi = load_infi_skip(weight_path)
    x_test = build_single_text(data)
    y_pred = infi.predict(x_test)[0]
    print("predict result:", [round(float(num), 2) for num in y_pred])
    return y_pred


def main():
    parser = argparse.ArgumentParser(description="Image processing script with argument control.")
    # function
    parser.add_argument('--train', action='store_true', help='Run training function')
    parser.add_argument('--pred', type=str, help='prediction')
    parser.add_argument('--infer', type=str, help='Run inference on a single image file path')
    parser.add_argument('--update', action='store_true', help='Run update function')
    parser.add_argument('--update_model', action='store_true', help='Run update function')
    parser.add_argument('--modality', type=str, default="image", help='input modality')
    # training set
    parser.add_argument('--epoch', type=int, default=15, help='Number of epochs for training')
    parser.add_argument('--learning_rate', type=float, default=0.005,
                        help='Learning rate for training (default: 0.005)')
    parser.add_argument('--dense', type=int, default=512, help='Dense layer size')
    parser.add_argument('--layers', type=int, default=1, help='Number of layers')
    parser.add_argument('--filters', type=int, default=16, help='Number of filters')
    # data position
    parser.add_argument('--train_file', type=str, default="./data/list_train_img.txt", help='file used for training')
    parser.add_argument('--test_file', type=str, default="./data/list_test_img.txt", help='file used for testing')
    parser.add_argument('--data_position', type=str, default="./data/pictures",
                        help='position of dataset used for training/testing')
    parser.add_argument('--name', type=str, default="infi", help='weight_name')
    parser.add_argument('--old_name', type=str, default="infi", help='old weight_name')
    args = parser.parse_args()

    train_file = args.train_file
    test_file = args.test_file
    train_path = args.data_position
    test_path = train_path
    modality = args.modality
    name = args.name

    if args.train:
        if modality == "image":
            train_img_skip(train_file=train_file, train_dir=train_path, test_file=test_file, test_dir=test_path,
                           weight_name=name, epoch=args.epoch, n_dense=args.dense, n_layers=args.layers,
                           n_filters=args.filters, learning_rate=args.learning_rate)
            evl_infi(data_file=test_file, data_dir=test_path, weight_name=name, modality=modality)
        if modality == "audio":
            train_audio_skip(train_file=train_file, train_dir=train_path, test_file=test_file, test_dir=test_path,
                             weight_name=name, epoch=args.epoch, n_dense=args.dense, n_layers=args.layers,
                             n_filters=args.filters, learning_rate=args.learning_rate)
            evl_infi(data_file=test_file, data_dir=test_path, weight_name=name, modality=modality)
        if modality == "video":
            train_video_skip(train_file=train_file, train_dir=train_path, test_file=test_file, test_dir=test_path,
                             weight_name=name, epoch=args.epoch, n_dense=args.dense, n_layers=args.layers,
                             n_filters=args.filters, learning_rate=args.learning_rate)
            evl_infi(data_file=test_file, data_dir=test_path, weight_name=name, modality=modality)
        if modality == "text":
            train_text_skip(train_file=train_file, test_file=test_file,
                            weight_name=name, epoch=args.epoch, n_dense=args.dense, n_layers=args.layers,
                            n_filters=args.filters, learning_rate=args.learning_rate)
            evl_infi(data_file=test_file, weight_name=name, modality=modality)

    elif args.update:
        old_name = args.old_name
        update_infi(old_weight_name=old_name, weight_name=name, train_file=train_file, train_dir=train_path,
                    test_file=test_file, test_dir=test_path, epoch=args.epoch,
                    learning_rate=args.learning_rate)
        evl_infi(data_file=test_file, data_dir=test_path, weight_name=name, modality=modality)

    elif args.update_model:
        old_name = args.old_name
        update_model(old_weight_name=old_name, weight_name=name, train_file=train_file, train_dir=train_path,
                     test_file=test_file, test_dir=test_path, epoch=args.epoch,
                     learning_rate=args.learning_rate)
        evl_infi(data_file=test_file, data_dir=test_path, weight_name=name, modality=modality)

    if args.pred:
        evl_infi(data_file=test_file, data_dir=test_path, weight_name=name, modality=modality)

    if args.infer:
        if modality == "image":
            infer_img_skip(data_path=args.infer, weight_name=name)
        if modality == "audio":
            infer_audio_skip(data_path=args.infer, weight_name=name)
        if modality == "video":
            infer_video_skip(data_path=args.infer, weight_name=name)
        if modality == "text":
            infer_text_skip(data=args.infer, weight_name=name)


if __name__ == "__main__":
    main()
