# Face Emotion Recognition (entry level)

Detects faces with a Haar cascade and classifies each as angry, happy, neutral or sad.

## Run
Use Python 3.10 to 3.13.

    pip install -r requirements.txt
    streamlit run app/app.py

A trained model is included (app/emotion_model.keras).

## Retrain
Extract dataset.zip here (it creates dataset/), then run `python train.py`.
To rebuild the dataset from source, see the top of prepare_data.py.

## Dataset
Source: https://github.com/muxspace/facial_expressions (repository licensed Apache-2.0).
The original source of each photo is not documented, so use it for learning only.
Faces were cropped to 48x48 grayscale, exact duplicates removed, happy and neutral
capped at 800, and each class split 80/20.

| class | train | test |
|---|---|---|
| angry | 170 | 43 |
| happy | 640 | 160 |
| neutral | 640 | 160 |
| sad | 107 | 27 |

## Results
Test accuracy is about 70% (macro F1 0.59). Happy and neutral work reasonably;
angry is weak and sad is poor, mainly because there are few examples.
The split is by image, not by person, so accuracy on new people may be lower.
No separate validation set is used; add one before tuning settings.
See results.txt for the full report.
