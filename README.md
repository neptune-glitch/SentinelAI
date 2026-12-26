# SentinelAI

SentinelAI is a local Streamlit dashboard that classifies NSL-KDD-shaped network
connection records as `normal`, `DoS`, `Probe`, `R2L`, or `U2R`. It displays
alerts and class counts, and can retrieve local response notes with ChromaDB
before asking Gemini for defensive explanation and remediation guidance.

## Setup

Use Python 3.10 or newer. From this folder, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Download the NSL-KDD train and test files into `data/`:

```text
data/KDDTrain+.txt
data/KDDTest+.txt
```

Run the included downloader (it downloads the original 43-column files from a
public GitHub mirror and checks the row counts, columns, and labels):

```powershell
python src\download_data.py
```

The original [UNB NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html)
describes the dataset and its required citation; its download is currently
unavailable. Cite Tavallaee et al., “A Detailed Analysis of the KDD CUP 99 Data
Set” (2009) when using the dataset.

The training script expects the standard headerless NSL-KDD rows, with 41
features, an attack label, and optionally the difficulty value. It validates
the files, trains a Random Forest, prints precision and recall per class for
the test set, and saves the fitted pipeline to `models/random_forest.joblib`.

```powershell
python src\train.py
```

Start the dashboard:

```powershell
streamlit run app.py
```

## Upload format

Upload a CSV with a header row containing all 41 NSL-KDD feature names. Column
order does not matter. Optional `label` and `difficulty` columns are ignored;
other unknown columns, missing features, empty values, and invalid numeric
values are rejected. The result includes `predicted_class` and `is_alert`.

## Gemini explanations

Set `GEMINI_API_KEY` in the local `.env` file. The local `.env` is ignored by
Git; copy `.env.example` to `.env` and enter your key locally. Explanations use
the Markdown/text notes in `knowledge/`, indexed locally with ChromaDB. Only the predicted attack class
and retrieved notes are sent to Gemini; uploaded connection rows are not sent.

The classifier's broad class prediction is a triage signal, not proof of an
incident. Verify alerts against authorized telemetry and your environment
before taking action.

## Results (KDDTest+, 22,544 records)

| Class | Precision | Recall |
|---|---|---|
| normal | 0.63 | 0.97 |
| DoS | 0.96 | 0.77 |
| Probe | 0.86 | 0.59 |
| R2L | 0.83 | 0.01 |
| U2R | 0.33 | 0.01 |

Accuracy: 73.7%, macro F1: 0.47.

**Limitations:** R2L and U2R attacks are mostly missed. NSL-KDD is an old benchmark, and the app analyses uploaded files, not live traffic.
