# Handwritten Digits Generator (GAN)

Generates realistic handwritten digit images using a Deep Convolutional
Generative Adversarial Network (DCGAN) trained on MNIST.

## Project structure

```
digits_gan/
├── models.py       # Generator and Discriminator architectures
├── train.py        # Training loop (downloads MNIST automatically)
├── generate.py      # Generate new digit images from a trained checkpoint
└── requirements.txt
```

## How it works

- **Generator**: takes a 100-dimensional random noise vector and upsamples
  it through transposed-conv-style blocks into a 28x28 grayscale image.
- **Discriminator**: a CNN classifier that tries to tell real MNIST digits
  apart from digits the Generator produces.
- The two are trained adversarially — the Generator gets better at fooling
  the Discriminator, and the Discriminator gets better at catching fakes —
  until the Generator produces convincing handwritten digits.

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --epochs 50 --batch-size 128
```

- MNIST downloads automatically into `./data/` on first run.
- Sample image grids are saved every epoch to `./samples/epoch_XXX.png`
  so you can watch quality improve over training.
- Checkpoints are saved every 10 epochs to `./checkpoints/`.
- Runs on GPU automatically if available (`cuda`), otherwise CPU (slower —
  expect ~1-2 min/epoch on CPU, seconds/epoch on a GPU).

## Generate digits from a trained model

```bash
python generate.py --checkpoint ./checkpoints/generator_epoch50.pt --num-images 25 --out ./generated/output.png
```

## Tips for better results

- 30-50 epochs is usually enough to get clearly digit-like samples on MNIST.
- If the Discriminator loss collapses to ~0 early, the Generator has likely
  stopped learning — try lowering the learning rate or adding a bit more
  noise/dropout.
- If samples look identical regardless of input noise ("mode collapse"),
  try reducing the Discriminator's relative strength (e.g. train it every
  other step) or add label smoothing to the adversarial loss.
