# AgeClassifier

AgeClassifier estimates age in years from 64 x 64 grayscale faces using a NumPy CNN.
Eight 3 x 3 filters with stride 2 and ReLU produce 7,688 features per face.
Two sigmoid layers feed a single linear output. Training minimizes mean squared
error (MSE). Mean absolute error (MAE) reports the average error in years.

## Getting started

1. Install the dependencies with `python -m pip install -r requirements.txt`.
2. Open `main.ipynb` in Jupyter using that environment. Run the cells to load
   the faces, train the model, generate training plots and save `models/age_classifier.npz`.
3. Run `evaluation.ipynb` to load the checkpoint and inspect test errors and example predictions.

```python
from age_classifier import AgeClassifier, age_memberships
from data import load_age_dataset

X_train, X_test, y_train, y_test = load_age_dataset()
model = AgeClassifier(AgeClassifier.AGE_FEATURES, 32, 20, 1, learning_rate=0.001)
model.load()  # Requires a trained checkpoint
age = model.predict(X_test[:1]).item()
print(age, age_memberships(age))
```

## Dataset and limitations

`data/ages.py` downloads the [Age Recognition Dataset](https://www.kaggle.com/datasets/rashikrahmanpritom/age-recognition-dataset)
through KaggleHub. It reads ages from filenames, normalizes pixels to [0, 1]
and reserves 20% of images for testing, stratified by folder.
The folders cover ages 6-20, 25-30, 42-48 and 60-98. The test set cannot
measure performance in the gaps. The example teen and young adult memberships
are adjustable and do not cover all ages.

Run `python -m unittest test_age_classifier` for gradient, checkpoint and membership tests.

## License

MIT. See [LICENSE](LICENSE).
