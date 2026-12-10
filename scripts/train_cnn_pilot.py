"""Train the single-channel, three-class SmallCNN pilot."""
import argparse

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from src import cnn, config, dataset, models


def load_images(indices):
    """Resize catalogue images in chunks rather than reading the HDF5 at once."""
    images = np.empty((len(indices), 64, 64, 1), dtype=np.uint8)
    offset = 0
    for _, block in dataset.iter_images(indices, band="r", chunk=128):
        for image in block:
            scale = (64 / image.shape[0], 64 / image.shape[1])
            images[offset, ..., 0] = ndimage.zoom(image, scale, order=1)
            offset += 1
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not config.GALAXY10.is_file():
        parser.error(f"Galaxy10 images are required at {config.GALAXY10}")
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must both be positive")

    torch.set_num_threads(args.threads)
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metadata = dataset.load_metadata().dropna(subset=["cls"])
    samples = dataset.make_splits(metadata).sort_values("index")
    labels = samples["y3"].to_numpy(dtype=int)
    splits = samples["split"].to_numpy()
    images = load_images(samples["index"].to_numpy())
    loaders = cnn.make_loaders(images, labels, splits, batch_size=64)
    counts = np.bincount(labels[splits == "train"], minlength=3)
    weights = counts.sum() / (3 * counts)
    net = cnn.SmallCNN(in_channels=1, n_classes=3)
    net, _, selection = cnn.train(
        net, loaders, epochs=args.epochs, class_weights=weights,
        device=device, patience=4,
    )
    pred, probabilities, actual = cnn.predict(net, loaders["test"], device=device)
    metrics = models.evaluate(actual, pred, probabilities, config.CLASS_NAMES_3)
    metrics.pop("confusion_matrix")
    metrics["n_test"] = len(actual)
    metrics["best_epoch"] = selection["best_epoch"]
    output = config.TABLES / "cnn-pilot-rerun.csv"
    pd.DataFrame([metrics]).to_csv(output, index=False)
    torch.save(net.state_dict(), config.MODELS / "cnn-pilot-rerun.pt")
    print(f"Saved {output}. Test accuracy: {metrics['OA']:.1%}")


if __name__ == "__main__":
    main()
