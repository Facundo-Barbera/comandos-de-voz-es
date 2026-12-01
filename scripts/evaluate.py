import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_noise, load_split
from src.evaluate import CONDITIONS, SNRS, accuracy_table, predict_labels, test_sets
from src.train import MODELS, load_model


def in_batches(function, audio, size=512):
    return np.concatenate([np.asarray(function(audio[i:i + size])) for i in range(0, len(audio), size)])


def evaluate():
    x_test, y_test = load_split("test")
    sets = test_sets(x_test, load_noise()["test"])
    models = {name: load_model(name) for name in ["base", *MODELS]}
    predictions = {name: {condition: predict_labels(model, audio) for condition, audio in sets.items()}
                   for name, model in models.items()}

    f1 = 100 * pd.DataFrame({name: {condition: f1_score(y_test, labels, average="macro")
                                    for condition, labels in by_condition.items()}
                             for name, by_condition in predictions.items()}).T
    f1["noisy average"] = f1[[f"{snr} dB" for snr in SNRS]].mean(axis=1)

    joint = models["joint"]
    to_logmel = joint.get_layer("logmel")
    clean = in_batches(to_logmel, x_test)
    errors = {}
    for condition in CONDITIONS:
        noisy = in_batches(to_logmel, sets[condition])
        rebuilt = joint.predict(sets[condition], batch_size=512, verbose=0)["reconstruction"]
        errors[condition] = {"noisy_input_mse": float(((noisy - clean) ** 2).mean()),
                             "reconstruction_mse": float(((rebuilt - clean) ** 2).mean())}
    return accuracy_table(predictions, y_test), f1, pd.DataFrame(errors)


def main():
    accuracy, f1, errors = evaluate()
    print("Tabla III: exactitud (%)")
    print(accuracy.round(1).to_string())
    print("\nTabla III: F1 macro (%)")
    print(f1.round(1).to_string())
    print("\nTabla IV: MSE del modelo multitarea (joint)")
    print(errors.round(3).to_string())


if __name__ == "__main__":
    main()
