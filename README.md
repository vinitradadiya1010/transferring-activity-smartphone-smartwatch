# Smartphone-to-Smartwatch Activity Recognition

A project on transferring human activity recognition from a smartphone to a smartwatch, with a web app to try the trained models. It uses the WISDM dataset (18 activities, 51 participants, 20 Hz).

On Render's free plan the app sleeps when idle, so the first visit can take about a minute.


Live App Link : https://transferring-activity-smatphone.onrender.com/        
Kaggle Notebook Link : https://www.kaggle.com/code/vinitradadiya/smartphone-to-smartwatch-activity-recognition-11

## How the frontend and backend connect

One FastAPI server runs both parts, so there is a single link and no separate frontend host.

```
Browser (index.html, React)
   |  sends: sensor file, model, activity, seconds
   v
FastAPI (app.py)
   |  reads the file, cuts it into 10-second windows,
   |  normalises them and runs the PyTorch model from results/
   v
Browser shows the predictions
```

| Part | File | Role |
|---|---|---|
| Frontend | `index.html` | Predict, Performance and About pages |
| Backend | `app.py` | Serves the page, runs predictions, supplies results |
| Models and results | `results/` | Trained weights, normalisation values, tables, charts |

React is loaded from the internet, so the browser needs a connection.

## Project files

```
app.py
index.html
requirements.txt
results/
    watch_scratch.pt
    transfer_finetune.pt
    coral_adapted.pt
    cnn_phone_accel_v2.pt
    final_comparison.csv
    (chart images)
    wisdm_raw/normalisation_stats.npz
smartphone-to-smartwatch-activity-recognition.ipynb
```

## Deployed on Render

| Setting | Value |
|---|---|
| Language | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Environment variable | `PYTHON_VERSION` = `3.12.8` |

Set **Root Directory** to the folder containing `app.py` if it is not at the top of the repository.

## Using the app

1. Choose a raw WISDM **accelerometer** `.txt` file. Each line is `participant,activity,timestamp,x,y,z;`
2. Choose a model. Use a phone file with **Phone CNN** and a watch file with **Watch CNN**. To show transfer, run one watch file through **Phone CNN**, **CORAL adapted** and **Transfer, fine-tuned**.
3. Choose **All activities** or one activity. A single activity is selected using the labels in the file.
4. Optionally enter **Seconds**. The minimum is 10, and values round down to a multiple of 10. Leave it empty to use the whole selection.
5. Click **Predict**.

## What we did, step by step

### Exploring the data

| Step | What was done |
|---|---|
| 1 | Imported the libraries |
| 2 | Located the WISDM dataset in Kaggle |
| 3 | Found the phone and watch, accelerometer and gyroscope files (50 ARFF files each) |
| 4 | Inspected the ARFF file format |
| 5 | Identified the columns and the 18 activity labels |
| 6 | Loaded an ARFF file into a table |
| 7 | Identified the activity, participant and feature columns |
| 8 | Cleaned the column names and analysed the activities (91 features) |
| 9 | Inspected the phone and watch data |
| 10 | Checked that all four sensors share the same 91 features |
| 11 | Validated 200 files (75,099 records): no missing, infinite or duplicate values |
| 12 | Saved the cleaned data as four CSV files |
| 13 | Plotted the activity distribution |
| 14 | Compared phone and watch data |
| 15 | Encoded the activities as numbers 0 to 17 |
| 16 | Analysed participants (44 appear in all four sensors) |
| 17 | Split participants into 30 training, 7 validation and 7 test |
| 18 (features) | Prepared the 91 features as CNN input |

### Building the final models (raw signals)

We then changed to raw signals, because a 1D CNN learns from the order of readings over time, which summary features do not have. This replaces the split and inputs from steps 17 and 18 above.

| Step | What was done |
|---|---|
| 18 (raw) | Cut the raw signals into 10-second windows and split participants 35/8/8 |
| 19 | Normalised the data, added augmentation and created data loaders |
| 20 | Trained the first 1D CNN on phone accelerometer data |
| 20B | Reduced overfitting with a smaller model, stronger regularisation and rotations |
| 21 | Evaluated the phone model on the test participants |
| 22 | Tested the phone model on watch data |
| 23 | Compared watch training from scratch with transfer learning |
| 24 | Applied CORAL domain adaptation without watch labels |
| 25 | Tried few-shot learning with 1% to 25% of watch labels |
| 26 | Compared all models, measured size and speed, and saved the results |

I have uploaded the .ipynb file, where I have ran all these steps and trained the model.

## Method

The models come from the notebook `smartphone-to-smartwatch-activity-recognition.ipynb`.

- **Input:** raw accelerometer x, y and z in non-overlapping 10-second windows (3 x 200).
- **Split:** by participant, with 35 for training, 8 for validation and 8 for testing, so nobody appears in more than one group.
- **Normalisation:** mean and standard deviation from training participants only.
- **Augmentation:** random scaling, noise and small 3D rotations on training data.
- **Model:** 1D CNN with three convolution blocks, 75,346 parameters, about 0.31 MB.

## Results

Test participants only. Precision, recall and F1 are macro averages over the 18 activities.

| Model | Tested on | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Phone CNN | Phone | 0.352 | 0.372 | 0.337 | 0.312 |
| Phone CNN | Watch | 0.325 | 0.321 | 0.326 | 0.305 |
| CORAL adapted (no watch labels) | Watch | 0.336 | 0.329 | 0.338 | 0.318 |
| Watch from scratch | Watch | 0.616 | 0.707 | 0.618 | 0.620 |
| Transfer, frozen layers | Watch | 0.565 | 0.650 | 0.567 | 0.567 |
| Transfer, fine-tuned | Watch | 0.620 | 0.714 | 0.623 | 0.628 |

### Few-shot learning on watch data

Mean test macro-F1 over 3 seeds, with 300 training updates per run.

| Watch labels used | From scratch | Transfer from phone |
|---|---|---|
| 1% | 0.429 | 0.517 |
| 5% | 0.455 | 0.549 |
| 10% | 0.483 | 0.561 |
| 25% | 0.492 | 0.550 |

### What the results show

- Transfer from the phone helped when watch labels were scarce.
- With all watch labels, fine-tuning and training from scratch performed about the same.
- CORAL gave only a small gain. No control run without the CORAL loss is saved, so the gain cannot be credited to CORAL alone.
- The fine-tuned transfer learning model achieved strong recognition performance for jogging (F1-score: 0.98), walking (F1-score: 0.87), and kicking (F1-score: 0.86). However, the model struggled to recognise eating sandwich (F1-score: 0.00) and eating pasta (F1-score: 0.15), indicating poor classification performance for these activities. This suggests that the model's performance varies considerably across activity classes, highlighting the need for further improvements in recognising less accurately classified activities.

## Running the notebook

1. Open it in Kaggle, attach the WISDM dataset and turn on a GPU.
2. Run the cells in order.

The earlier steps explore the dataset's precomputed ARFF features. The final models use the raw signals, starting at the cell titled "STEP 18: BUILD CNN INPUT WINDOWS FROM RAW WISDM SIGNALS". The last cell saves the models and results to `har_results.zip`, which goes into `results/`.

## Limitations

- Only the 18 WISDM activities can be predicted.
- Data from other devices must match the WISDM format, units and sampling rate, and may be predicted less accurately.

## Dataset

Weiss, G. (2019). *WISDM Smartphone and Smartwatch Activity and Biometrics Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HK59

## Insturctions to run the app 

Requirements: Python 3.12, an internet connection and a web browser.

1. Download the repository (**Code → Download ZIP**) and extract it.
2. Open a terminal in the folder that contains `app.py`.
3. Install the packages:

   ```
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```
   python -m uvicorn app:app --reload
   ```

5. Open http://127.0.0.1:8000.
6. On **Predict**, upload a raw WISDM accelerometer `.txt` file, choose a model and click **Predict**.

OR 

We can directly run on the render app link provided, just we need to provide the data file.
