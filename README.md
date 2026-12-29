# Denoising and Contractive Autoencoders

Activity Report — Neural Networks and Deep Learning (22CS73 / 22CSL78),
Sharnbasva University, Kalaburagi. VII Semester, Academic Year 2026–2027.

## Team
- SUNITA B KHASKI – USN: SG23CSE154
- VENKATESH REDDY – USN: SG23CSE166
- SHARANGOUDA – USN: SG24CSE505
- SUJAL RATHOD – USN: SG24CSE506

## About
Denoising and contractive autoencoders are two approaches to robust
representation learning. The Denoising Autoencoder (DAE) reconstructs clean
images from noise-corrupted inputs. The Contractive Autoencoder (CAE) adds a
Jacobian penalty so the latent representation stays stable under small input
changes. Both use a shared encoder–decoder design (784 → 256 → 32 → 256 → 784)
on the MNIST dataset and are compared using MSE and PSNR.

## Requirements
- Python 3
- TensorFlow

```bash
pip install tensorflow
```

## Usage
```bash
python denoising_contractive_autoencoders.py
```

## Files
- `denoising_contractive_autoencoders.py` — DAE + CAE implementation
- `Denoising-and-Contractive-Autoencoders-Activity-Report.pdf` — activity report
