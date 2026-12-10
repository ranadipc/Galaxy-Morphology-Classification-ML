# Galaxy Morphology Classification

Study-Oriented Project by Ranadip Chakraborty and Aaditya Sinha at BITS Pilani, K. K. Birla Goa Campus, supervised by Prof. Prasanta Kumar Das.

We reproduced the feature-based workflow of Barchi et al. on Galaxy10 DECaLS. The traditional models use five measurements of galaxy appearance. A small convolutional neural network (CNN) provided an initial comparison using image pixels.

![Examples of galaxy classes from Galaxy10 DECaLS](results/figures/class_examples.png)

## Results

| Task | Best traditional model | Overall accuracy | Majority baseline |
| --- | --- | ---: | ---: |
| Elliptical vs spiral | SVM | 83.5% | 57.7% |
| Elliptical, unbarred spiral, barred spiral | SVM and Random Forest | 69.3% | 42.3% |

Both traditional tasks used 1,086 test galaxies with complete measurements. The three-class Random Forest identified 41 of 199 barred spirals and classified 117 of them as unbarred. The [confusion matrices](results/figures/confusion_3class.png) show the errors by model.

The initial single-channel CNN reached **88.4% overall accuracy** on 1,154 test images. The two methods have different test coverage, so we would measure the gain by testing both on the same galaxies. The original feature-setting search sampled from the full labelled collection. A follow-up should restrict that search to training data before scoring the final models.

## Run the traditional models

With Python 3.12, run these commands from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m scripts.04_train_tml
```

The feature table and class split are included, so this run needs no image download. The script writes tables and figures to `results/`. The original runs are saved in [reference-results](reference-results/). Small differences across dependency versions are possible.

## Regenerate features or run the CNN

Download [Galaxy10_DECals.h5](https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5) to `data/raw/`. Feature extraction uses the saved settings in `results/tables/best_parameters.json`.

```powershell
python -m scripts.03_extract_features --source render
python -m scripts.04_train_tml
```

For the CNN pilot, install [PyTorch](https://pytorch.org/get-started/locally/) for your machine, then run `python -m scripts.train_cnn_pilot`. This trains a compact CNN on 64 by 64 images with one input channel. Training time depends on the hardware. See the [saved pilot result](reference-results/cnn-pilot.csv).

## Sources

- Barchi et al. (2020), [Machine and Deep Learning applied to galaxy morphology](https://doi.org/10.1016/j.ascom.2019.100334).
- [Galaxy10 DECaLS dataset](https://astronn.readthedocs.io/en/latest/galaxy10.html) and [Galaxy Zoo DECaLS](https://doi.org/10.1093/mnras/stab2093).
- [CyMorph reference implementation](https://github.com/paulobarchi/CyMorph).
