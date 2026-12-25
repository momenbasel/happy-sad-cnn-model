"""Check or classify one local image with a trusted binary image model."""

import argparse
import json
from pathlib import Path


def prepare_datasets(data_dir="data"):
    import tensorflow as tf

    data = tf.keras.utils.image_dataset_from_directory(data_dir, shuffle=False, batch_size=None)
    data = data.map(lambda images, labels: (images / 255, labels))
    if len(data) < 3:
        raise ValueError("Provide at least three images for training, validation and testing")
    data = data.shuffle(min(len(data), 256), seed=42, reshuffle_each_iteration=False)
    val_size = max(1, int(len(data) * .2))
    test_size = max(1, int(len(data) * .1))
    train_size = len(data) - val_size - test_size
    train = data.take(train_size)
    val = data.skip(train_size).take(val_size)
    test = data.skip(train_size + val_size).take(test_size)
    return train.batch(32), val.batch(32), test.batch(32)


image_exts = ['jpeg', 'jpg', 'bmp', 'png']
#
# for image_class in os.listdir(data_dir):
#     for image in os.listdir(os.path.join(data_dir, image_class)):
#         image_path = os.path.join(data_dir, image_class, image)
#         try:
#             img = cv2.imread(image_path)
#             tip = imghdr.what(image_path)
#             if tip not in image_exts:
#                 print('image not in ext list {}'.format(image_path))
#                 os.remove(image_path)
#         except Exception as e:
#             print('issue with {}'.format(image_path))


###train

# data_dir = 'data'
#
# model = Sequential()
#
# model.add(Conv2D(16, (3,3), 1 , activation='relu'))
#
# model.add(Conv2D(16, (3,3), 1, activation='relu', input_shape=(256,256,3)))
# model.add(MaxPooling2D())
# model.add(Conv2D(32, (3,3), 1, activation='relu'))
# model.add(MaxPooling2D())
# model.add(Conv2D(16, (3,3), 1, activation='relu'))
# model.add(MaxPooling2D())
# model.add(Flatten())
# model.add(Dense(256, activation='relu'))
# model.add(Dense(1, activation='sigmoid'))
#
# model.compile('adam', loss=tf.losses.BinaryCrossentropy(), metrics=['accuracy'])
# logdir='logs'
#
# tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir)
# hist = model.fit(train, epochs=20, validation_data=val, callbacks=[tensorboard_callback])
#



##test
# pre = Precision()
# re = Recall()
# acc = BinaryAccuracy()
#
# for batch in test.as_numpy_iterator():
#     X, y = batch
#     yhat = model.predict(X)
#     pre.update_state(y, yhat)
#     re.update_state(y, yhat)
#     acc.update_state(y, yhat)
#
#
#
# print(pre.result(), re.result(), acc.result())



##save
# model.save(os.path.join('models','imageclassifier.h5'))
# new_model = load_model('imageclassifier.h5')
# new_model.predict(np.expand_dims(resize/255, 0))


def read_image(path):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        if Image.MAX_IMAGE_PIXELS is not None and source.width * source.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Image too large. Resize it before running this example.")
        return ImageOps.exif_transpose(source).convert("RGB")


def classify(score, threshold):
    if not 0 <= score <= 1:
        raise ValueError("Expected one sigmoid score from 0 to 1")
    return "sad" if score > threshold else "happy"


def predict(image, model_path):
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    pixels = tf.keras.utils.img_to_array(image)
    resized = tf.image.resize(pixels, (256, 256)) / 255
    scores = model.predict(tf.expand_dims(resized, 0), verbose=0)
    if getattr(scores, "shape", None) not in ((1,), (1, 1)):
        raise ValueError("Expected one output per image from a binary classifier")
    return float(scores.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=Path("sad.jpg"))
    parser.add_argument("--model", type=Path, default=Path("models/imageclassifier.h5"),
                        help="trusted local Keras model")
    parser.add_argument("--threshold", type=float, default=0.5, help="scores above this value use the sad label")
    parser.add_argument("--check", action="store_true", help="decode the image and check for a model file without loading it")
    parser.add_argument("--json", action="store_true", help="print a machine-readable result")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if not args.image.is_file():
        parser.error("Image not found. Pass a local image as the first argument.")
    try:
        from PIL import Image
        image = read_image(args.image)
    except ImportError:
        parser.error("Image decoding requires Pillow. Install it with python -m pip install Pillow.")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(f"Cannot decode image: {exc}")

    result = {"width": image.width, "height": image.height, "mode": image.mode,
              "model_present": args.model.is_file() and args.model.stat().st_size > 0}
    if not args.check:
        if not result["model_present"]:
            parser.error("Model missing or empty. Supply a trusted local model with --model.")
        try:
            score = predict(image, args.model)
            result.update(label=classify(score, args.threshold), score=score, threshold=args.threshold)
        except ImportError as exc:
            parser.error(f"Prediction requires TensorFlow and its dependencies: {exc}")
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"Cannot run model: {exc}")

    if args.json:
        print(json.dumps(result))
    else:
        print(f"Image   {image.width} x {image.height} RGB")
        if args.check:
            print("Model   File present, contents unchecked" if result["model_present"] else "Model   Missing or empty")
        else:
            print(f"Label   {result['label']}")
            print(f"Score   {result['score']:.4f} (sad threshold > {args.threshold:g})")
    return 0 if result["model_present"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
