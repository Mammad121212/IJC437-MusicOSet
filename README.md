# Predicting Relative Chart Success Using Audio Features

**IJC437 Introduction to Data Science | University of Sheffield**

A reproducible Python project investigating the relationship between acoustic characteristics and relative chart success using the MusicOSet dataset (1964–2018).

## Project overview

The study compares audio features between relatively successful and less successful charting songs, evaluates four supervised classification models against a majority-class baseline and examines standardised numerical logistic regression coefficients.

The unit of analysis is a song-year observation. The original binary target (`is\_pop`) indicates whether a song's annual chart score exceeds the mean for that year. Original labels were retained throughout data cleaning.

The final analytical dataset contains **24,289 song-year observations** representing **19,689 unique songs**. Of these, 9,582 (39.45%) are relatively successful and 14,707 (60.55%) are less successful.

## Research questions

1. How do audio characteristics differ between relatively successful and less successful charting songs?
2. How effectively can machine learning models predict relative chart success using audio features alone?
3. Which standardised numerical audio features exhibit the strongest associations with relative chart success within the fitted logistic regression model?

## Data source

[MusicOSet](https://marianaossilva.github.io/DSW2019/index.html) combines Spotify acoustic features and musical metadata with Billboard chart information. The dataset paper is [MusicOSet: An Enhanced Open Dataset for Music Data Mining (Silva et al., 2019)](https://marianaossilva.github.io/DSW2019/assets/data/paper.pdf).

The four source tables required by the notebooks are `songs.csv`, `acoustic\_features.csv`, `song\_pop.csv` and `song\_chart.csv`. Other source tables, lyrics and third-party literature PDFs are not required to reproduce the analysis. Obtain the original source files from the dataset authors and retain their documentation and applicable usage terms.

## Project structure

The following structure describes the working Google Drive project and the planned repository organisation. Raw inputs and generated outputs are kept separate.

```text
IJC437\_MusicOSet/
├── README.md
├── notebooks/
│   ├── 01.Data\_Audit.ipynb
│   ├── 02.Data\_Cleaning.ipynb
│   ├── 03\_Exploratory\_Data\_Analysis.ipynb
│   ├── 04\_Data\_Preparation.ipynb
│   ├── 05\_Classification\_Modelling.ipynb
│   └── 06\_Report\_Figures.ipynb
├── data/
│   ├── musicoset\_metadata/
│   │   └── songs.csv
│   ├── musicoset\_songfeatures/
│   │   └── acoustic\_features.csv
│   ├── musicoset\_popularity/
│   │   ├── song\_pop.csv
│   │   └── song\_chart.csv
│   ├── acoustic\_features\_clean.csv
│   ├── songs\_clean.csv
│   ├── song\_pop\_clean.csv
│   ├── analysis\_data.csv
│   ├── metadata\_review\_log.csv
│   ├── song\_cleaning\_log.csv
│   ├── annual\_cleaning\_log.csv
│   ├── cleaning\_summary.csv
│   └── prepared\_data/
│       ├── train\_song\_ids.csv
│       ├── test\_song\_ids.csv
│       ├── train\_encoded.csv
│       ├── test\_encoded.csv
│       ├── train\_scaled.csv
│       └── test\_scaled.csv
├── eda\_outputs/
├── classification\_outputs/
└── report\_figures/
```

## Notebook workflow

|Notebook|Purpose|
|-|-|
|01 — Data Audit|Checks original datasets, missing values, duplicates, feature ranges, label consistency and potential metadata mismatches.|
|02 — Data Cleaning|Applies documented exclusions and retains unresolved metadata uncertainty. Exports cleaned datasets and review logs.|
|03 — Exploratory Data Analysis|Examines acoustic feature distributions, comparisons between classes, correlations and annual patterns. Exports 11 CSV summaries.|
|04 — Data Preparation|Uses the saved song-level split, encodes categorical features and standardises numerical predictors. Exports four prepared datasets.|
|05 — Classification Modelling|Evaluates a majority-class baseline and four classification models; exports performance metrics, confusion matrices and regression coefficients.|
|06 — Report Figures|Produces Figures 2–4 from the cleaned analytical dataset and saved classification results, without refitting models or altering the data.|

## How to run

### Full analysis in Google Colab

1. Create a folder named `IJC437\_MusicOSet` in Google Drive under **My Drive**.
2. Place the four original MusicOSet CSV files in the corresponding `data/musicoset\_.../` subfolders shown above.
3. Copy the original saved `train\_song\_ids.csv` and `test\_song\_ids.csv` into `data/prepared\_data/`. Do not regenerate these files.
4. Create the `eda\_outputs/` and `classification\_outputs/` folders if they do not already exist.
5. Copy the six notebooks to `notebooks/` (rename the downloaded final figure notebook to `06\_Report\_Figures.ipynb` if necessary).
6. Open each notebook in Google Colab. Mount Google Drive when prompted and run the cells from top to bottom, following the numerical order from 01 to 06.
7. Check the intermediate outputs before proceeding to the next notebook. The notebook exports replace existing files with matching names; preserve a copy of original results if needed.

The notebooks use Google Drive paths beginning with `/content/drive/MyDrive/IJC437\_MusicOSet/`. If the project folder is stored elsewhere, update the relevant paths in the notebooks. Notebook 06 creates the `report\_figures/` folder automatically.

### Recreate the report figures without retraining

If the original saved outputs are available, open only Notebook 06. It requires:

* `data/analysis\_data.csv`
* `classification\_outputs/confusion\_matrices.csv`
* `classification\_outputs/numerical\_coefficients.csv`

The notebook produces three 300 DPI PNG files in `report\_figures/`. The methodology diagram (Figure 1) was prepared separately in the report.

## Software environment

The recorded Colab environment for the original modelling analysis was:

|Software|Version|
|-|-|
|Python|3.13.18|
|pandas|2.2.3|
|NumPy|2.4.6|
|scikit-learn|1.6.1|
|Matplotlib|3.10.0|
|Seaborn|0.13.2|

These are the versions reported by the original modelling notebook. Colab environments can change; check the installed versions before rerunning. Saved split identifiers support consistent data allocation, but library-version differences can affect model results. The report figures use saved results rather than retraining.

## Reproducibility and model evaluation

The 70:30 training/testing split was made at the unique song identifier level with `random\_state=42`. The saved identifier files retain the original allocation and prevent the same song ID from occurring in both sets.

|Dataset|Unique songs|Song-year observations|
|-|-:|-:|
|Training|13,782|17,001|
|Testing|5,907|7,288|
|Total|19,689|24,289|

Only 13 acoustic features are used as predictors. Key and time signature are one-hot encoded; mode retains its binary representation. This produces 27 predictor columns. Numerical standardisation is fitted on training data only. Logistic Regression and KNN use the scaled representation, whereas tree-based models use unscaled encoded predictors.

## Key findings

|Model|Accuracy|Positive-class recall|Positive-class F1|Macro F1|
|-|-:|-:|-:|-:|
|Majority Class Baseline|60.19%|0.00%|0.000|0.376|
|Logistic Regression|60.15%|0.62%|0.012|0.381|
|Decision Tree|60.19%|0.00%|0.000|0.376|
|Random Forest|59.10%|10.79%|0.174|0.451|
|KNN|54.58%|32.99%|0.366|0.506|

* Audio characteristic distributions overlap substantially between the two success groups.
* None of the four classification models exceeded the majority-class baseline accuracy. KNN achieved the highest macro F1-score and positive-class recall, but missed 1,944 of the 2,901 relatively successful test observations.
* Energy (−0.145), speechiness (−0.098) and loudness (+0.096) had the largest absolute standardised numerical logistic regression coefficients.

### Report figures

After running Notebook 06 (and adding the resulting PNG files to the repository), the following relative links provide the key visualisations:

* [Figure 2 — Distributions of selected numerical audio features](report_figures/IJC437_Figure2_Audio_Features.png)
* [Figure 3 — Identification of relatively successful test observations by model](report_figures/IJC437_Figure3_Model_Comparison.png)
* [Figure 4 — Standardised numerical logistic regression coefficients](report_figures/IJC437_Figure4_Logistic_Coefficients.png)

## Limitations

The study is restricted to songs already represented in the charts. Artist popularity, marketing and social influence are not predictors. Some recording identities remain uncertain following metadata-based validation. The models were evaluated using one saved song-level split, without cross-validation or future-year prediction. Descriptive differences and model coefficients do not establish statistical significance or causality.

## Video walkthrough

The link to the video walkthrough (maximum four minutes) will be added here before the coursework is submitted.

