# Steel Surface Vision

Choose a close-up of a single defect on hot-rolled steel strip. An eleven-class convolutional neural network ranks the possible defect types. You can use your own photo or one of the two examples. Inference runs on your device.

[Open the classifier](https://chingchen414.github.io/steel-surface-vision/) · [Download the entire project as a ZIP](https://github.com/ChingChen414/steel-surface-vision/archive/refs/heads/main.zip)

## Try it locally

1. Download and extract the project ZIP.
2. Open `offline/Steel_Vision_Offline.html` in Edge or Chrome. This single file includes the model and both examples. It works without an internet connection or a Python installation.
3. Try the scratch example, then the finishing roll imprint example. To test your own photo, select an image with one visible defect and run the classifier. Scores rank all eleven labels.

To serve the multi-file website locally, run this command in the extracted project folder and open [the local site](http://127.0.0.1:8000/).

```shell
python -m http.server 8000 --bind 127.0.0.1
```

## Run the trained model in Python

From the extracted project folder, run the following in a Python virtual environment. The trained checkpoint is included. The first command installs the dependencies.

```shell
python -m pip install -r model_source/requirements.txt
python model_source/vision.py predict assets/4001.jpg --device cpu
```

The expected top prediction is `scratches`. Substitute the path to your photo to classify another image. The [model guide](model_source/README.md) covers environment setup, downloading the two training datasets, training, evaluation and rebuilding the browser model.

## What the model recognizes

The network takes a 96 × 96 grayscale image and predicts one label for the whole photo. It recognizes crazing, inclusion, patches, pitted surface, rolled-in scale, scratches, finishing roll printing, iron sheet ash, oxide scale from the plate system, oxide scale from the temperature system and red iron. A photo of healthy steel also receives one of these labels. The model cannot certify that a part is defect-free or localize a defect.

| Held-out images | Correct | Accuracy |
| --- | ---: | ---: |
| NEU steel strip | 248 / 250 | 99.2% |
| X-SDD steel strip | 255 / 275 | 92.7% |
| Combined | 503 / 525 | 95.81% |

The five newly added X-SDD categories account for 184 correct predictions on 200 held-out images. Performance depends on the material and camera setup. In a separate check on MVTec photos of scratched metal nuts, the classifier identified scratches in 0 of 23 whole-object photos. The [evaluation record](model_source/expanded/results/metrics.json) includes the checkpoint identifier and per-class counts.

The steel-strip datasets come from the [NEU authors](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm) and the [X-SDD authors](https://doi.org/10.3390/sym13040706). Credits for the two included examples are in [assets/CREDITS.txt](assets/CREDITS.txt).
