# Waste image classification

Rank ten waste categories with MobileNetV2 using Keras and the PyTorch backend.

## Inspect the saved run

Run `python review.py` with Python 3.10+ to read [the archived output](examples.json). No model or network access is required.

The first prediction was wrong on all three examples (paper, metal and plastic). Inspect the top three scores to see where the model confuses materials. A next experiment would compare preprocessing on a separate, labeled set.

These three samples illustrate behavior. They cannot establish accuracy on unseen data.

## Run inference on a new image

Use a Python 3.12 virtual environment. Supply a trusted, compatible keras checkpoint at `modeller/MobileNetV2_best.keras`. Model weights, training data and source photographs are excluded. Match the class ordering and input dimensions in [class_info.json](modeller/class_info.json).

```sh
python -m pip install -r requirements.txt
python infer.py sample.jpg --output results
```

The command writes a JSON report to the chosen directory. Each entry contains the three highest scoring labels.
