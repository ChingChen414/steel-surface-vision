# Steel Surface Vision

[Open the photo classifier](https://chingchen414.github.io/steel-surface-vision/). Choose a close-up of one visible defect on a hot-rolled steel strip. The six-class convolutional network runs in the browser. Your file stays on your device.

The categories are crazing, inclusion, patches, pitted surface, rolled-in scale and scratches. Scores rank these six possibilities. Photos of healthy steel, multiple defects, a different material or a finished part require separate assessment. The model has no healthy or unknown class. This release classifies the whole image.

## What changed

An earlier classifier trained on NEU images predicted inclusion for 131 of 134 X-SDD scratch photos. On 87 scratch images assigned to the later training partition, reversing grayscale intensities raised the original model’s scratch matches from 0 to 84. Applying the same change to 154 slag-inclusion photos reduced correct matches from 88 to 2. This experiment identified sensitivity to whether a mark appears bright or dark against its surroundings.

The deployed classifier uses the same six-output CNN and input resolution (96 × 96). Its training included NEU and two corresponding X-SDD categories with basic flips. Six outputs were available for every prediction. X-SDD slag inclusions were mapped to inclusion, and surface scratches to scratches.

| Held-out images | Earlier classifier | Deployed classifier |
|---|---:|---:|
| NEU, all six classes | 249/250 | 249/250 |
| X-SDD, surface scratches | 0/27 | 27/27 |
| X-SDD, slag inclusions | 36/48 | 43/48 |
| MVTec AD, scratched metal nuts (whole object) | 0/23 | 0/23 |

The X-SDD test images were excluded from fitting and checkpoint selection. The team had already seen aggregate errors for this archive, and had seen the NEU/X-SDD test results before finalizing which candidate to deploy. The deployed candidate ranked highest on validation. MVTec was evaluated after this choice. Even centering on the annotated scratches did not recover these 23 examples. The observed improvement is specific to the steel-strip data tested here.

## Data credits

- [NEU surface defect database](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm), Kechen Song and Yunhui Yan.
- [X-SDD paper](https://doi.org/10.3390/sym13040706), Xinglong Feng, Xianwen Gao and Ling Luo. The two demonstration photos are credited in [assets/CREDITS.txt](assets/CREDITS.txt). They are illustrations from the training-side data.
- [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) provided the separate metal-nut evaluation images. The website does not distribute them.
