# Run the steel surface classifier locally

The GitHub Pages demo uses the eleven-class SteelCNN in `expanded/results/model.pt`. The checkpoint includes its architecture identifier, image size, ordered labels and learned weights. You can classify a photo immediately after installing the Python dependencies. The training images are needed only for evaluation or retraining.

## Predict one photo

Download and extract the repository ZIP or clone it. Open a terminal in its `model_source` folder. The following Windows PowerShell commands use Python 3.13 and a separate virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vision.py predict "../assets/4001.jpg" --device cpu
```

On macOS or Linux, run the following in the same folder.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python vision.py predict "../assets/4001.jpg" --device cpu
```

The X-SDD example `4001.jpg` should return `scratches` with the released checkpoint. Replace the sample path with your own photo. The output contains the predicted label and eleven softmax scores ordered from highest to lowest. The public example is a demo input. The reported accuracy comes from the separate holdout described below.

For all remaining commands, use the same virtual environment interpreter in place of `python`. CPU is sufficient for inference and evaluation. For GPU training, install the matching CUDA build of the same PyTorch version using the [official installation instructions](https://pytorch.org/get-started/locally/).

## Recalculate the published result

```bash
python prepare_data.py
python improved/experiment.py prepare --device cpu
python expanded/expand.py prepare --device cpu
python expanded/expand.py test --device cpu
```

The first command downloads and verifies the two authors' ZIP archives and extracts the NEU images locally. The next two commands build the training, validation and test manifests. The final command evaluates the two supplied checkpoints and writes `expanded/results/test_predictions.csv`, `confusion.csv` and `metrics.json`. Compare the six-class and eleven-class models on images whose labels both can predict. In the JSON, `website_correct` refers to the older adapted six-class model and `expanded_correct` to the eleven-class release.

| Released eleven-class checkpoint | Correct / evaluated | Accuracy |
| --- | ---: | ---: |
| All held-out images | 503 / 525 | 95.81% |
| NEU | 248 / 250 | 99.20% |
| X-SDD | 255 / 275 | 92.73% |
| Five newly added classes within X-SDD | 184 / 200 | 92.00% |

The manifests assign 2,045 images to training, 457 to validation and 525 to testing. Nine additional images were excluded as near-duplicates in the combined manifest. The datasets contain pictures from a limited set of acquisition conditions. These results measure performance on held-out benchmark images. The model always chooses a known defect, including when a submitted photo depicts healthy steel or an unrelated object. It predicts one label per image and provides no location.

## Retrain the three stages

Use a second checkout if you want to retain the released weights. These commands write new checkpoints and metrics to the corresponding stage folders. Run them in sequence.

```bash
python prepare_data.py
python vision.py train
python improved/experiment.py all
python expanded/expand.py all
```

1. **NEU baseline.** `vision.py` trains a six-class CNN on single-category NEU images, starting from random weights. It selects the highest validation accuracy and breaks ties using validation loss.
2. **Six-class adaptation.** `improved/experiment.py` compares three training variants from the baseline checkpoint. It adds X-SDD scratch and inclusion photographs to the two mixed-source variants. It exports the mixed-source winner selected by validation. The team had previously examined the original six-class holdout during development.
3. **Eleven-class expansion.** `expanded/expand.py` reuses the adapted feature extractor and its six learned classifier rows. It initializes five new rows for the five remaining X-SDD categories. It trains two sampling schemes and selects by validation recall averaged across classes within each dataset, then equally across the two datasets. The published checkpoint used class-balanced sampling at epoch 25. The final test score above is ordinary accuracy.

The input is EXIF-oriented grayscale, bilinearly resized to 96 × 96 and scaled to [−1, 1]. Three convolutional blocks learn texture and shape features. Combined average and maximum pooling feeds the final eleven-output layer. The training scripts record their seeds and support `--device cpu` or `--device cuda`. Fresh training on different PyTorch builds or hardware can select different epochs and weights. For the original predictions, evaluate the released weights directly. The original training environment used Python 3.13.13 and PyTorch 2.12.0.dev20260408+cu128 on an RTX 5070. A clean Windows environment with Python 3.13.13 and the versions in `requirements.txt` reproduced the 503/525 result on CPU and rebuilt the browser weights and offline page.

| Stage | Checkpoint under this folder | Released SHA-256 |
| --- | --- | --- |
| Six-class baseline | `results/model.pt` | `b6e95583e8b80cd83fddb18b2543c29806ac18a829a43d8329749d8338b86d96` |
| Six-class adaptation | `improved/results/model.pt` | `ae85291e5719f68e6f62f6535cb4c58b8613ff945d84d625aef0c433de2cf9bc` |
| Eleven-class release | `expanded/results/model.pt` | `fb4d9095ca8f7086697e23bd8060ceb1886b2abb57b86a7bed5c935d14d35179` |

## Rebuild the browser version

From the `model_source` folder of the downloaded repository, run the following command. It reads the eleven-class checkpoint and its matching evaluation record. No training downloads are required for the released checkpoint.

```bash
python expanded/build_demo.py
```

The build fuses each convolution with its batch-normalization parameters and exports the evaluation weights to `../model/weights.bin` and `../model/model.json`. It bundles the same JavaScript inference kernel, weights and sample photos into `../offline/Steel_Vision_Offline.html`, which you can open directly in a browser. To test the multi-file website, switch to the repository root, run `python -m http.server 8000 --bind 127.0.0.1`, then open `http://127.0.0.1:8000/`. If you trained new weights, run the final evaluation before building so the saved checkpoint and evaluation record match.

## Dataset sources

- **NEU Surface Defect Database (NEU-DET).** Use the authors' NEU-DET archive with the six steel surface classes and XML annotations. If manual download is needed, place the original ZIP at `data/raw/neu_det.zip`. Expected SHA-256 is `cf04bb0b05d364f23e05031b191b20b908a0e5eb11466df74ee7fba98ec835d5`. [NEU authors' dataset page](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm)
- **X-SDD.** Xinglong Feng, Xianwen Gao and Ling Luo (2021) contributed seven hot-rolled strip defect categories. We map `surface scratch` and `slag inclusion` to the overlapping NEU categories, giving eleven outputs across the two datasets. For manual setup, place the pinned repository ZIP at `data/raw/x_sdd.zip`. Expected SHA-256 is `7ddbb1168e406a03aace6e62558026b89da214dce15aa714af5fbc1a06fd7e07`. [Authors' repository at the pinned revision](https://github.com/Fighter20092392/X-SDD-A-New-benchmark/tree/adf880814dbd365c73fc3643019272b5637fecc2) · [X-SDD paper](https://doi.org/10.3390/sym13040706)
