# My Lab Repository

# CSPC - Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW<n>/Lab <X>/.
## Setup
Create the environment for a given lab:
conda env create -f PW<n>/Lab\ <X>/environment.yml
conda activate cspc
---
## PW1 - Lab A: Reproducible Foundations

**Pre-Questions:**

**Which pytest tool checks that an error is raised?**

it is pytest.raises(). you can check what you expect and use match 

**Which pytest tool compares floating-point values with a tolerance?**

it is pytest.approx(). it is very useful because if you want to check some calculation and your numbers are float, use approx, because if you dont use it, for example, 0.1+0.2=0.3 will be wrong.

**what i built?**

i built conda environment file, CSPC repository with git, atom decay simulation with the help of speed.py.

**speed comparison:**

Pure-Python loop: 1.9490 seconds
NumPy version:    0.0002 seconds
NumPy is 11421.14 times faster

**Tests?**

all tests are passed

**Conclusion:**

From the answer of speed.py, we saw how fast Numpy is instead of pure python loop, that shows when we are working on large simulations, Numpy is much more useful than original, and also there was no problems with atom decay tests, all tests are passed.


## PW1 --- Lab B

The observed data showed an exponential decrease over time. The observed
points are almost same with the analytical decay law
N(t)=N0e^{-0.3t}, although there were some differences between the measured
values and the analytical curve.

The Snakemake pipeline automates the generation of the figure by using
`decay_observed.csv` as input, running `plot.py`, and producing `figure.png` as
the output. It also avoids from repeating the step when the input files have not changed.

## PW2 --- Lab A

**Mean Acceleration Measured:** 
approximately -9.81 (confirming free fall).

**Why Acceleration is Noisy:** 
finding the derivative makes small measurement errors much bigger, so doing it twice turns tiny mistakes into huge jumps in the acceleration.

**What Integrating Back Showed:** 
integration acts like a running sum where random noise errors cancel each other out, successfully cleaning up the noise and recovering the original position within about 1 metre.


# CSPC - PW2 Lab B: Optimization

## Part 2A: Easy Function f(x) = (x-3)^2 + 1
starting from x_0=0, all three methods (gradient descent, Newton's method, SLSQP) successfully reach the global minimum at x=3.

## Part 2B: Harder Landscape g(x)=x^4-3x^2+x+5

* **Do the methods agree?** no from x_0=0 (they end up in different places). yes from x_0 = 2 (all methods find the right-side minimum at x approximately 1.140).
* **Did Newton land on a minimum or maximum?** 
* From x_0 = 0, Newton landed at x approximately 0.171 where g<0, which is a **maximum**. Newton only looks for slope=0, not a minimum.
* From x_0 = 2, Newton landed on a **minimum** (g>0).
* **How did the starting point change the result?** the starting point changes everything on a hard landscape because different spots trap the methods in different valleys or hills.

## Part 3: Fit a Reaction Rate 

find the rate constant k for a first-order decay C(t)=C_0e^{-kt} by minimizing the squared error between noisy data and the model.
using SLSQP, the fitted rate constant is k approximately 0.25. the generated plot (kinetics.png) shows the fitted curve passing closely through the measured data points.

## Part 4 — Chemical Equilibrium

for H₂ + I₂ ⇌ 2HI, i found the equilibrium extent x using Newton’s method and SLSQP minimisation. both methods gave approximately x=0.66, giving H2=0.34 mol, I2=0.34 mol, and HI=1.33 mol.

## Part 5 — Titration Equivalence Point

i calculated the slope of the pH curve using np.gradient() and used np.argmax() to find its maximum. The equivalence point was approximately 50 mL, where the pH changes most rapidly.

..............

##Summary:

kinetics:

for the simple function, all three methods—gradient descent, Newton's method, and SLSQP—agreed and found the minimum at x≈3.

for the harder function, the methods did not always agree. newton's method finds a stationary point rather than necessarily a minimum. Starting from x=0, it reached a maximum, while starting from x=2, it reached a minimum. this shows that the starting point and optimisation method can affect the result.


the fitted first-order rate constant was:

k≈0.25

equilibrium:

for H2+I2⇌2HI, both Newton's method and SLSQP gave:

    x=0.667

    H2=0.333 mol

    I2=0.333 mol

    HI=1.333 mol

titration:

the calculated titration equivalence point was approximately:

V=50 mL

## CSPC ------ PW3:

Session 1: characterising the data and normality

1. data loading & subsetting

dataset shape: the heart disease dataset contains 300+ patient rows and multiple columns.

continuous variables: four continuous variables were isolated for analysis: age, chol, trestbps, and thalach.

2. distribution shapes

age: displays symmetric, "bell-shaped" distribution centered.

chol: displays right-skewed distribution, with most values around standard levels and long tail extending toward higher cholesterol measurements.

trestbps: shows moderate right-skew, with the bulk of observations concentrated in normal blood pressure ranges and higher values tapering off.

thalach: features reasonably symmetric distribution spanning across the observed patient heart rate range.

3. normality verdicts and reasoning
age: considered approximately normal based on visual symmetry around the mean.

chol: considered right-skewed due to the extended right tail. non-parametric methods or transformations should be considered for tests requiring normality.

trestbps: considered right-skewed due to positive skewness.

thalach: considered approximately normal based on balanced, bell-shaped spread.

Session 2: drawing conclusions

4. is the effect real?

hypothesis Test: patients were split into two groups based on the target column to check whether their thalach genuinely differs.

method and result: given that thalach is approximately normally distributed, a standard difference test was applied.

conclusion: patients without heart disease reach a significantly higher maximum heart rate compared to those with heart disease.

uncertainty and visualization: means for both groups were quantified alongside their standard errors and plotted. the visual spread and error bars confirm a clear separation between the two group means.

5. do two things move together?

relationship: the relationship between age and thalach was quantified using correlation analysis.

interpretation: age and thalach exhibit a negative correlation; as age increases, thalach tends to decrease

6. the naive analysis

initial association: upon loading chemicals_cancer.csv, benzene and cadmium were tested for their association with tumour malignancy.

naive conclusion: taken at face value, one of the chemicals appears to have a much stronger association, falsely pointing to it as the primary driver of malignancy.

7. confounding variables and causation reveal

controlling for confounders: a relationship between two variables can be driven by a third confounding variable influencing both. by filtering the dataset to restrict analysis to patients with similar pollution exposure levels, the associations were recomputed.

final verdict: once the confounding variable is accounted for, the naive association vanishes or shifts.

causation vs correlation: the analysis reveals which chemical is the real cause and which one only looked guilty due to confounding.

# PW4 - Machine Learning

Run everything with:
`snakemake --cores 1`

## Session A - Concrete Strength

Dataset: UCI Concrete Compressive Strength (Yeh, 1998), 1030 rows, 8 features.

### A1. Variables
- `cement`, `slag`, `ash`, `water`, `superplastic`, `coarse_agg`, `fine_agg`: kg/m^3
- `age`: day
- `strength` (target): MPa

### A2. Cleaning
- 25 duplicate rows removed -> 1005 rows left. 0 missing values.
- Duplicates are bad because the same row can end up in both train and test, which gives fake high test scores.
- `coarse_agg` (801-1145), `fine_agg` (594-992.6), and `cement` (102-540) are much bigger than `superplastic` (0-32.2) and `age` (1-365), so we need scaling later.
- `results/A2_scatter.png`: strength goes up with cement (with a lot of spread), and rises fast with age at first then flattens out.

### A3. Split
- 80/20 split (`random_state=42`): 804 train, 201 test.

### A4. Linear Regression
- Equation: `strength = -23.3893 + 0.11667*cement + 0.09807*slag + 0.08458*ash - 0.13139*water + 0.33148*superplastic + 0.01552*coarse_agg + 0.02065*fine_agg + 0.11064*age` (units: MPa, MPa/(kg/m^3), MPa/day)
- Metrics: train RMSE = 10.0018, test RMSE = 11.1913, test MAE = 8.8953, train R2 = 0.6099, train adj R2 = 0.6059, test R2 = 0.5802.
- `results/A4_residuals.png`: residuals vs log(age) show a curved pattern instead of random scatter around 0, meaning the data is non-linear and linear regression underfits.

### A5. Polynomial Regression
| degree | p | train RMSE | test RMSE | train R2 | train adj R2 | test R2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 10.0018 | 11.1913 | 0.6099 | 0.6059 | 0.5802 |
| 2 | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7984 | 0.7686 |
| 3 | 164 | 4.3961 | 5.9515 | 0.9246 | 0.9053 | 0.8813 |
| 4 | 494 | 2.3339 | 39.4096 | 0.9788 | 0.9448 | -4.2061 |

- Best degree: **3** (lowest test RMSE 5.9515, highest test R2 0.8813).
- At degree 4: p=494 is too big for 804 training rows, so it memorises noise (train RMSE drops to 2.33, test RMSE jumps to 39.41 and test R2 goes negative).
- Adjusted R2 (0.9448) doesn't catch this overfitting on its own because it's still calculated on the training set—only test error shows the collapse.

### A6. Classification (strength >= 40 MPa)
- **KNN (`results/A6_knn.png`):** K=1 overfits (100% train), large K underfits. Chose `K=7`. Scaled test acc = 0.8358, unscaled = 0.8209 (scaling stops large features from dominating distances).
- 5 splits (`random_state=0..4`): `[0.801, 0.8507, 0.8209, 0.8358, 0.806]`, std = 0.0185. Since the spread is 0.0185, small differences (like 0.8358 vs 0.8209) can just be split luck.

**Decision Tree (`results/A6_tree.png`):**
| depth | leaves | train_acc | test_acc |
| --- | --- | --- | --- |
| 1 | 2 | 0.7550 | 0.7015 |
| 2 | 4 | 0.7550 | 0.7015 |
| 3 | 8 | 0.8396 | 0.7960 |
| 4 | 16 | 0.8694 | 0.8259 |
| 5 | 26 | 0.8893 | 0.8458 |
| 6 | 38 | 0.9303 | 0.8408 |
| 8 | 61 | 0.9726 | 0.8557 |
| None | 80 | 0.9975 | 0.8806 |

- As depth grows, train accuracy hits ~1.0 and the gap with test accuracy widens (overfitting).
- Chose `max_depth=4` (16 leaves): easy to read compared to 80 leaves, while still getting 0.8259 test accuracy.
- Top 2 levels:
```
|--- age <= 42.00
|   |--- cement <= 257.70
|   |--- cement >  257.70
|--- age >  42.00
|   |--- superplastic <= 6.45
|   |--- superplastic >  6.45
```
- Root split is `age <= 42.00` days, which makes physical sense because concrete needs curing time to reach 40 MPa.

### A7. Metrics (`results/A_metrics.csv`)
| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN (K=7) | 54 | 15 | 18 | 114 | 0.8358 | 0.7826 | 0.7500 | 0.7660 |
| Tree (depth=4) | 58 | 21 | 14 | 108 | 0.8259 | 0.7342 | 0.8056 | 0.7682 |

- Dangerous mistake: **False Positive (FP)** (saying weak concrete is >= 40 MPa). **Precision** controls this.
- Thresholds (KNN):
  - `t=0.3`: CM=[106, 23, 11, 61], P=0.726, R=0.847
  - `t=0.5`: CM=[114, 15, 18, 54], P=0.783, R=0.750
  - `t=0.7`: CM=[118, 11, 33, 39], P=0.780, R=0.542
  - `t=0.9`: CM=[128, 1, 54, 18], P=0.947, R=0.250
- Chose `t=0.9` for safety on a construction site because it drops FPs to just 1 (Precision = 0.947). Cost: Recall drops to 0.250 (many good mixes get rejected and need re-testing).

### A8. Feature Importance (`results/A8_importance.png`)
| Feature | Raw_Coef | Std_Coef | Tree_Imp | KNN_Perm | Tree_Perm |
| --- | --- | --- | --- | --- | --- |
| cement | 0.1167 | 12.1188 | 0.2895 | 0.1646 | 0.1932 |
| slag | 0.0981 | 8.4373 | 0.0199 | 0.0552 | 0.0000 |
| ash | 0.0846 | 5.4395 | 0.0000 | 0.0159 | 0.0000 |
| water | -0.1314 | -2.8279 | 0.0371 | 0.0680 | 0.0098 |
| superplastic | 0.3315 | 1.9708 | 0.1929 | 0.0663 | 0.1706 |
| coarse_agg | 0.0155 | 1.1990 | 0.0080 | 0.0384 | 0.0000 |
| fine_agg | 0.0206 | 1.6699 | 0.0861 | 0.0808 | 0.0663 |
| age | 0.1106 | 6.8945 | 0.3666 | 0.1757 | 0.1338 |

- Raw coefficients have different units (`superplastic` looks biggest at 0.3315), while standardised coefficients show `cement` (12.12), `slag` (8.44), and `age` (6.89) matter most per standard deviation.
- `cement` and `age` are top features across the methods, which matches concrete engineering (water-to-cement ratio and curing age).
- High importance only shows correlation in the data, not causation (PW3).

### Bonus (Session A)
- `log(age)` test R2 = 0.8037, `log(age) + w/b` test R2 = 0.8064.
- Using physics beats degree-2 polynomial (0.7686) with only 8 features instead of 44.

---

## Session B - Wine Chemistry

Dataset: UCI Wine (Forina et al.), 178 wines, 13 chemical features, 3 cultivars.

### B1. Data & Scales
- `proline` (278-1680, std 314.91) and `magnesium` (70-162, std 14.28) have the biggest ranges/std; `nonflavanoid_phenols` (std 0.124) and `hue` (std 0.229) have the smallest.

### B2. Raw PCA
- Raw PC1 explained variance = 0.9981. `proline` dominates (loading 0.9998) just because its numbers are huge, so raw PC1 isn't a real chemical summary.

### B3. Scaled PCA (`results/B3_scree.png`, `results/B3_pca_scatter.png`)
- 8 PCs keep 92.02% (>=90%) of the variance; PC1-PC2 keep 55.41% (0.3620 + 0.1921).
- PC1 is pushed positive by `flavanoids` (0.42), `total_phenols` (0.39), `od280/od315` (0.38) and negative by `nonflavanoid_phenols` (-0.30), `malic_acid` (-0.25), `alcalinity_of_ash` (-0.24).
- PC2 is pushed positive by `color_intensity` (0.53), `alcohol` (0.48), `proline` (0.36) and negative by `hue` (-0.28), `od280/od315` (-0.16).
- Scatter plot looks like ~3 groups.

### B4. K-Means (`results/B4_elbow.png`)
- `n_init=1` (`random_state=0..7`): `[1277.93, 1278.76, 1277.93, 1277.93, 1279.97, 1278.76, 1282.46, 1278.76]`. Values differ due to random starting centres; `n_init=10` runs it 10 times and keeps the lowest inertia.
- Elbow is at `k=3`. We can't just minimise inertia because it always drops as k grows (0 at k=178).

### B5. Clusters (`results/B5_clusters.png`)
- Sizes: Cluster 0 = 65, Cluster 1 = 51, Cluster 2 = 62.
- Cluster 0: lowest alcohol (12.25), lowest color_intensity (2.97), lowest proline (510.17).
- Cluster 1: highest malic_acid (3.31) and color_intensity (7.23), lowest flavanoids (0.82) and hue (0.69).
- Cluster 2: highest alcohol (13.68), proline (1100.23), total_phenols (2.85), and flavanoids (3.00).

### B6. Reveal (`results/B_agreement.csv`)
| Version | Agreement |
| --- | --- |
| Scaled (Z) | 0.9663 |
| Raw (X) | 0.7022 |
| PC1-PC2 only | 0.9663 |

- Raw (X) is worst (0.7022) because `proline` dominates distances. Scaling (Z) fixes it (0.9663), and PC1-PC2 keeps enough info to match it (0.9663).
- 96.6% agreement without labels shows the 3 cultivars have clearly different chemical profiles.

### B7. Snakemake
- Command: `snakemake --cores 1`
- `snakemake -n`: dry run showing the plan (`fetch` -> `session_a`, `session_b` -> `all`) without running anything.
- Second `snakemake --cores 1`: says `Nothing to be done` because outputs are already up to date.
- Editing `sessionA.py`: only `session_a` (and `all`) reruns; `session_b` and `fetch` don't because their inputs didn't change.

### Bonus (Session B)
- `KNN(5)` scaled test acc = 0.9333, `KNN(5)` PCA(2) = 0.9333.
- Not completely fair to compare with B6 because KNN used the true labels to train (and was tested on a 25% split), while K-Means had no labels.

# PW5 - Signal Processing (Earthquake Analysis)

Run the pipeline with:
`snakemake --cores 1`

## 1. Look at the record (`results/1_record.png`)
- The first, weaker P-wave shaking shows up most clearly on **Z** (vertical).
- The later, stronger S-wave shaking is largest on **N** and **E** (horizontal).
- Zooming on the first 60 s: the station is not completely still—there is always small background noise.

## 2. The spectrum (`results/2a_fft_index_vs_freq.png`, `results/2b_spectrum_loglog.png`)
- `fftfreq` turns array indices into real frequencies in Hz. The spectrum is mirrored around 0 Hz because a real signal has symmetric positive and negative frequency components.
- Quiet part (first 60 s): strongest around **0.15 Hz** (the ocean microseism).
- Earthquake energy: added mostly between **0.5 Hz and 10 Hz**.

## 3. Inverse transform and band-pass filter (`results/3c_removed.png`)
- `np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` is `True`. Frequency-domain filtering relies on this so we can zero out unwanted frequencies and transform back without distorting the rest of the signal.
- Cut-offs `a = 0.5 Hz` and `b = 10 Hz`: 0.5 Hz removes the slow microseism/drift (~0.15 Hz), and 10 Hz removes high-frequency noise above the main earthquake band.
- `Z - clean` shows the low-frequency microseism wave plus high-frequency jitter that was removed.

## 4. The envelope (`results/4_envelopes.png`)
- **Too short (0.05 s):** the envelope is still spiky and wiggles with individual wave cycles.
- **Too long (5 s):** the envelope smears out the P and S bumps together and shifts/blurs the exact arrival time.
- **0.5 s** is a good balance.

## 5. Arrival times (`results/5_arrivals.png`)
- `t_P = 108.42 s`, `t_S = 144.08 s`.
- `find_peaks` maximum of horizontal envelope: `146.73 s` (2.65 s later than `t_S`).
- Using the maximum instead of the start would make `t_S - t_P` too large and overestimate the distance (by ~23 km here).

## 6. Distance and origin time
- `R = 306.13 km`.
- A 1 s error in `t_S` changes `R` by **+/- 8.58 km**.
- Origin time: `t_P - R / v_P = 59.04 s`.

## 7. Spectrogram (`results/7_spectrogram.png`)
- P-wave arrives around 108 s with higher frequencies, S-wave around 144 s with mid frequencies, and surface waves follow later with the lowest frequencies.
- The spectrogram shows **when** each frequency arrives, whereas the single FFT spectrum in step 2 loses all time information.

## 8. Magnitude
- `PGV = 1.5105 cm/s`, `M = 6.66`.
- `log10(R)` corrects for waves getting weaker as they spread out with distance—ignoring it would underestimate the magnitude of a farther earthquake.
- For `M + 1` at the same distance, `log10(PGV)` increases by `0.55`, so PGV is `10^0.55 ≈ 3.55` times larger.

## 9. Both earthquakes (`results/events.csv`, `results/report.txt`)

| event | t_P (s) | t_S (s) | R (km) | PGV (cm/s) | M |
| --- | --- | --- | --- | --- | --- |
| seismogram_A.csv | 108.42 | 144.08 | 306.13 | 1.510 | 6.66 |
| seismogram_B.csv | 84.25 | 102.43 | 156.07 | 0.571 | 5.36 |

- **Closer:** `seismogram_B.csv` (156.07 km)
- **Stronger:** `seismogram_A.csv` (M = 6.66)

## 10. Snakemake
- Command: `snakemake --cores 1`
- Second run: reports `Nothing to be done` because `results/report.txt` and `results/events.csv` already exist and are newer than their inputs.
- Changing wording in `report.py`: only `report` reruns (`analyse` is skipped).
- Changing cut-off `b` in `analyse.py`: `analyse` reruns first, which updates `results/events.csv`, and then `report` reruns automatically. This saves time by only recomputing what actually changed.

