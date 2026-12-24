import argparse
import json
from pathlib import Path
import os
import numpy as np

from PIL import Image, ImageOps


def waste_predictions(model_path, labels_path, inputs):
    os.environ["KERAS_BACKEND"] = "torch"
    import keras

    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    names = {int(index): name for name, index in labels["class_indices"].items()}
    translated = labels["class_names_tr"]
    size = tuple(labels["img_size"])
    model = keras.saving.load_model(model_path, compile=False)

    for path in inputs:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize(size)
        batch = np.asarray(image, dtype=np.float32)[None] / 255.0
        scores = np.asarray(model.predict(batch, verbose=0))[0]
        if len(scores) != len(names) or not np.isfinite(scores).all():
            raise ValueError("Model çıktısı sınıf bilgileriyle eşleşmiyor.")
        top_indices = np.argsort(scores)[-3:][::-1]
        yield {
            "image": path.name,
            "top3": [
                {
                    "class": names[index],
                    "label": translated.get(names[index], names[index]),
                    "confidence": float(scores[index]),
                }
                for index in top_indices
            ],
        }


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Atık görüntüsü sınıflandırma')
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=root / "demo-ciktilari")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assets = root / "modeller"
    predictions = waste_predictions(assets / "MobileNetV2_best.keras", assets / "class_info.json", args.images)
    report = json.dumps(list(predictions), ensure_ascii=False, indent=2)
    (args.output / "atik-sonuclar.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
