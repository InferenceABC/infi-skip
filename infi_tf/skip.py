"""
InFi-Skip functions
"""
import tensorflow as tf
from tensorflow.keras import layers
from .modality_nn import build_image_nn, build_video_nn, build_audio_nn, build_text_nn
import time
import os
from pathlib import Path


def build_classifier(x, n_dense, dropout, n_model):
    """
    binary classifier for making SKIP decision

    Args:
        x (Tensor)
        n_dense (int): the number of dense units
        dropout (float): dropout ratio

    Returns:
        out (Tensor)
    """
    x = layers.Dense(n_dense, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_model, activation="sigmoid")(x)
    return out


def build_infi_skip(modality, input_shape=None, n_dense=200, dropout=0.5, n_models=1,
                    n_layers=2, n_filters=32, n_frames=None,
                    vocab_size=None, emb_len=None):
    """
    build InFi-Skip model

    Args:
        n_models: number of models(labels)
        modality (string): in ["image", "video", "audio", "text", "vector"]
        input_shape (tuple of int)
        n_dense (int): the number of dense units
        dropout (float): dropout ratio in classifier
        n_layers (int): [image, video, audio] the number of conv layers
        n_filters (int): [image, video, audio] the number of conv filters
        n_frames (int): [video] the number of stacked frames
        vocab_size (int): [text] the size of vocabulary
        emb_len (int): [text, vector] the length of embedding

    Returns:
        infi_skip (Model): tf.keras.Model instance
    """
    assert (modality in ["image", "video", "audio", "text", "vector"])
    if modality == "image":
        if not input_shape:
            input_shape = (224, 224, 3)
        inp, x = build_image_nn(input_shape, n_filters, n_layers)
    elif modality == "video":
        if not input_shape:
            input_shape = (224, 224, 3)
        if not n_frames:
            input_shape = 10
        inp, x = build_video_nn(input_shape, n_frames, n_filters, n_layers)
    elif modality == "audio":
        if not input_shape:
            input_shape = (500, 129, 1)
        inp, x = build_audio_nn(input_shape, n_filters, n_layers)
    elif modality == "text":
        inp, x = build_text_nn(input_shape, vocab_size, emb_len)
    else:
        print("please choose one mode within [\"image\", \"video\", \"audio\"]")
        return

    out = build_classifier(x, n_dense, dropout, n_models)
    infi_skip = tf.keras.Model(inp, out)
    return infi_skip


def train_infi_skip(infi_skip, train_data, freeze_ratio=0.0, learning_rate=0.001, batch_size=32, epochs=20,
                    val_data=None, log_dir=None, weight_dir=None,
                    optimizer=None, pre="infi_skip", loss="binary_crossentropy",
                    monitor="val_binary_accuracy", mode="max"):
    """
    train InFi-Skip model

    Args:
        optimizer:
        infi_skip (Model): InFi-Skip model
        train_data (tf.data.Dataset): training dataset
        learning_rate (float)
        batch_size (int)
        epochs (int)
        val_data (tf.data.Dataset): validation dataset
        log_dir (str): /path/to/tensorboard-log/
        weight_dir (str): /path/to/weight/
    Returns:
        res (History)
    """
    total_layers = len(infi_skip.layers)
    freeze_up_to = int(total_layers * freeze_ratio)
    for layer in infi_skip.layers[:freeze_up_to]:
        layer.trainable = False
    infi_skip.summary()

    if optimizer is None:
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    infi_skip.compile(optimizer=optimizer, loss=loss, metrics=["binary_accuracy"])

    callbacks = list()
    timestr = time.strftime("%Y%m%d-%H%M%S")
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        tb_callback = tf.keras.callbacks.TensorBoard(log_dir=os.path.join(log_dir, timestr))
        callbacks.append(tb_callback)
    if weight_dir is not None:
        Path(weight_dir).mkdir(parents=True, exist_ok=True)
        ckpt_callback = tf.keras.callbacks.ModelCheckpoint(
            os.path.join(weight_dir, pre + f"_b.h5"),
            monitor=monitor,
            mode=mode,
            save_best_only=True
        )
        callbacks.append(ckpt_callback)

    if val_data is not None:
        validation_data = val_data.batch(batch_size)
    else:
        validation_data = None
    train_d = train_data.batch(batch_size)
    res = infi_skip.fit(train_d, batch_size=batch_size, epochs=epochs, callbacks=callbacks,
                        validation_data=validation_data, verbose=1)
    # infi_skip.export('weights/infi_savedmodel')
    infi_skip.save(os.path.join(weight_dir, pre + f".h5"), include_optimizer=False)
    return res


def update_infi_skip_model(old_model, new_n_models, n_dense=None, dropout=None):
    """
    Update the InFi-Skip model by replacing the existing classifier with a new one.

    Args:
        old_model (Model): The original InFi-Skip model.
        new_n_models (int): Number of output units in the new classifier.
        n_dense (int, optional): Number of units in the dense layer of the new classifier.
                                 Defaults to the number of units in the second-to-last layer of the old model.
        dropout (float, optional): Dropout rate for the new classifier.
                                   Defaults to the dropout rate of the third-to-last layer of the old model.

    Returns:
        Model: Updated InFi-Skip model with a new classifier.
    """
    # 找到特征提取器最后一层
    feature_layer = old_model.layers[-4]  # 倒数第三层（分类器之前）
    feature_output = feature_layer.output

    # 创建新分类器
    x = layers.Dense(n_dense or old_model.layers[-3].units,
                     activation="relu")(feature_output)
    x = layers.Dropout(dropout or old_model.layers[-2].rate)(x)
    new_output = layers.Dense(new_n_models, activation="sigmoid")(x)

    # 构建新模型
    new_model = tf.keras.Model(inputs=old_model.input, outputs=new_output)

    # 冻结特征提取层
    for layer in new_model.layers[:-2]:  # 最后两层是新分类器
        layer.trainable = False

    # 复制原始权重（除分类器外）
    for layer in new_model.layers[:-2]:
        if layer.name in [l.name for l in old_model.layers]:
            orig_layer = old_model.get_layer(layer.name)
            layer.set_weights(orig_layer.get_weights())

    return new_model


def update_infi_skip(weight_path, train_data, num, test_data=None, pre="infi", weight_dir="weights/skip/", epochs=5,
                     learning_rate=0.003):
    """
    Load an existing InFi-Skip model, update its classifier, and retrain it.

    Args:
        weight_path (str): Path to the weights file of the existing InFi-Skip model.
        train_data (tf.data.Dataset): Training dataset.
        num (int): Number of output units in the new classifier.
        test_data (tf.data.Dataset, optional): Validation dataset. Defaults to None.
        pre (str, optional): Prefix for saving the updated model's weights. Defaults to "infi".
        weight_dir (str, optional): Directory to save the updated model's weights. Defaults to "weights/skip/".
        epochs (int, optional): Number of epochs for training the updated model. Defaults to 5.

    Returns:
        History: Training history of the updated model.
    """
    infi_skip = load_infi_skip(weight_path)
    updated_model = update_infi_skip_model(old_model=infi_skip, new_n_models=num)
    res = train_infi_skip(infi_skip=updated_model, train_data=train_data,
                          learning_rate=learning_rate, batch_size=32, epochs=epochs, val_data=test_data,
                          freeze_ratio=0.0, weight_dir=weight_dir,
                          pre=pre)
    best_val_acc = max(res.history['val_binary_accuracy'])
    print(best_val_acc)


def load_infi_skip(weight_path):
    """
    load InFi-Skip model checkpoint

    Args:
        weight_path (str): /path/to/checkpoint.h5

    Returns:
        m (Model): InFi-Skip model
    """
    m = tf.keras.models.load_model(weight_path)
    return m


def eval_skip(y_true, y_pred, threshold=0.5):
    """
    Evaluate the performance of the InFi-Skip model predictions.

    Args:
        y_true (list or np.array): True binary labels.
        y_pred (list or np.array): Predicted probabilities.
        threshold (float, optional): Threshold to determine positive class predictions. Defaults to 0.5.

    Returns:
        tuple: A tuple containing label accuracy and filtered rate.
               - label_acc (float): Accuracy of the predicted labels compared to true labels above the threshold.
               - filtered_rate (float): Proportion of predictions below the threshold.
    """
    wrong_count = 0
    filtered_count = 0
    for y1, y2 in zip(y_true, y_pred):
        if y1 == 1 and y2 < threshold:
            wrong_count += 1
        if y2 < threshold:
            filtered_count += 1

    total_num = len(y_true)
    filtered_rate = filtered_count / total_num
    label_acc = 1. - wrong_count / total_num

    return label_acc, filtered_rate
