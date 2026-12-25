# Happy and sad image classifier

This exercise applies a binary classifier to a single image. The output is a model label. A face image cannot establish how someone feels.

## Check the inputs

Use a virtual environment with Python 3 and Pillow. No dataset, model weights or example photos ship with this repository.

```sh
python3 -m pip install Pillow
python3 main.py example.png --model models/imageclassifier.h5 --check
python3 -m unittest discover -s tests
```

The check decodes the image, corrects its orientation and reports its RGB dimensions. It checks whether the model file exists and has content without importing TensorFlow or opening the model. Exit status 1 means the model is missing or empty. Invalid images or options return 2.

## Run a prediction

Install a TensorFlow build compatible with your Python environment and supply a local Keras model you trust. Loading an untrusted model can execute code.

```sh
python3 main.py example.png --model models/imageclassifier.h5 --threshold 0.5 --json
```

The model must accept a batch of 256 by 256 RGB images with values scaled to 0 through 1 and return one sigmoid score per image. A score above the threshold selects the `sad` class. All other valid scores select `happy`. Verify this label order against your model. The score is a raw output, not a calibrated probability.

Use `--help` for options. Running without arguments keeps the original `sad.jpg` and `models/imageclassifier.h5` paths. Inference does not open a plot or load training data.
