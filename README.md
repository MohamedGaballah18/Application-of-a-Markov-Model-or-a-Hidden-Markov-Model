# Markov Chains and Hidden Markov Models: Two Python Projects

This repository contains two notebook-based projects that apply probabilistic state models to real-world time-series data:

1. **Traffic Volume Analysis using a Markov Chain**
2. **Room Occupancy Pattern Discovery using a Hidden Markov Model (HMM) and Baum–Welch**

Both projects use Python to preprocess time-series data, estimate probabilistic models, verify their mathematical properties, and interpret the results.

---

## Repository Contents

| File | Description |
|---|---|
| `Project_1.ipynb` | Markov Chain analysis of hourly traffic volume |
| `Project2_BaumWelch.ipynb` | HMM implementation and Baum–Welch training for room occupancy patterns |

---

# Project 1 — Traffic Volume Analysis using a Markov Chain

## Overview

The first project studies how traffic volume changes over time using a **Discrete-Time Markov Chain**. Hourly traffic observations from the westbound I-94 highway in Minneapolis–St. Paul are grouped into three states:

- **Low**
- **Medium**
- **High**

The transition matrix is estimated from consecutive hourly observations and is then used to investigate short-term and long-term traffic behavior.

## Dataset

- **Dataset:** Metro Interstate Traffic Volume
- **Source:** UCI / dataset copy hosted on GitHub
- **Location:** Westbound I-94, Minneapolis–St. Paul, Minnesota, USA
- **Original observations:** 48,204
- **Main features used:** `traffic_volume` and `date_time`

Other dataset fields include weather and holiday information, but traffic volume is the variable used to define the Markov states.

## Methodology

1. Load and inspect the traffic dataset.
2. Remove exact duplicate records and resolve duplicated timestamps by keeping one record per timestamp.
3. Sort observations chronologically and check the hourly time intervals.
4. Divide `traffic_volume` into Low, Medium, and High categories using the one-third and two-third quantiles.
5. Count transitions between consecutive hourly states.
6. Normalize transition counts to construct the transition probability matrix \(P\).
7. Analyze multi-step behavior by calculating \(P^n\), for \(n = 2, 3, 10, 50, 200\).
8. Calculate the stationary distribution by solving \(\pi P = \pi\).
9. Perform an absorption analysis by treating High as an absorbing target state.

## Main Results

### Stationary Distribution

| Traffic State | Probability | Long-run Percentage |
|---|---:|---:|
| Low | 0.337791 | 33.78% |
| Medium | 0.331298 | 33.13% |
| High | 0.330911 | 33.09% |

The stationary distribution indicates that the estimated model spends approximately one-third of the long run in each traffic state. The result is also checked by comparing the rows of \(P^{200}\) with the stationary distribution.

### Absorption Analysis

For this experiment, High is treated as an absorbing target state. The expected time to first reach High is:

| Starting State | Expected Time |
|---|---:|
| Low | Approximately 19.66 hours |
| Medium | Approximately 12.04 hours |

This is an artificial absorbing-state experiment used to measure the expected time to reach High; the original traffic chain does not naturally have an absorbing state.

## Visualizations

The notebook includes:
- Traffic-state transition diagram.
- Multi-step transition and state-distribution analysis.
- Convergence plots toward the stationary distribution.
- Stationary-distribution bar chart.
- Absorption-analysis visualizations.

---

# Project 2 — Room Occupancy Pattern Discovery using HMM and Baum–Welch

## Overview

The second project implements a **Discrete Hidden Markov Model (HMM)** and trains it using the **Baum–Welch algorithm**, an Expectation-Maximization (EM) method.

The goal is to discover hidden room activity patterns from sensor observations, mainly CO2 and Light measurements. The model uses three hidden states, which are interpreted after training as:

- Empty / inactive room
- Transition
- Occupied / active room

The actual `Occupancy` labels are kept out of model training and are used only for post-training evaluation.

## Dataset

- **Dataset:** Occupancy Detection
- **Source:** UCI Machine Learning Repository, dataset ID 357
- **Reference:** Candanedo and Feldheim (2016)
- **Original observations:** 20,560
- **Sensors include:** Temperature, Humidity, Light, CO2, and HumidityRatio
- **Target label:** `Occupancy`

The data is organized into one training sequence and two testing sequences:

| Split | Rows |
|---|---:|
| Training (`datatraining`) | 8,143 |
| Test (`datatest`) | 2,665 |
| Test (`datatest2`) | 9,752 |

Observations are sampled approximately once per minute.

## Preprocessing and Observation Encoding

The model uses CO2 and Light to form discrete observation symbols:

- CO2 is represented by three levels: Low, Medium, and High.
- Light is represented by two levels: Off and On.
- Combining both variables produces six possible observation symbols.

The CO2 background baseline is estimated from the training data and reused for testing. The `Occupancy` label is not used to create the observation symbols or train the HMM.

## HMM Configuration

The model has **three hidden states** and **six observation symbols**.

Its parameters are:

- \(\pi\): Initial hidden-state probability distribution.
- \(P\): Hidden-state transition probability matrix.
- \(E\): Observation emission probability matrix.

## Implementation

The notebook manually implements the main HMM and Baum–Welch components:

1. **Forward Algorithm** — computes scaled forward probabilities.
2. **Backward Algorithm** — computes backward probabilities using the same scaling factors.
3. **Gamma** — calculates posterior probabilities for individual hidden states.
4. **Xi** — calculates posterior probabilities for pairs of consecutive hidden states.
5. **M-step** — re-estimates \(\pi\), \(P\), and \(E\) using all training sequences.
6. **Baum–Welch** — repeats the E-step and M-step until convergence.

Numerical scaling is used to improve stability for long observation sequences.

## Verification

The notebook checks:
- Forward and Backward dimensions and normalization.
- Gamma and Xi normalization.
- Consistency between Gamma and Xi.
- Validity and normalization of re-estimated HMM parameters.
- Non-decreasing log-likelihood during Baum–Welch training.

## Main Results

### Convergence

With the manual initialization, the algorithm reached the stopping tolerance after **9 iterations**.

| Metric | Result |
|---|---:|
| Initial log-likelihood | -11,235.78 |
| Final log-likelihood | -2,812.91 |
| Tolerance | \(10^{-4}\) |
| Maximum iterations | 500 |
| Stopping reason | Tolerance reached |

The log-likelihood was verified to be non-decreasing throughout the run.

### Interpretation of the Learned States

| Learned State | Time Share | Mean CO2 | Mean Light | Approx. Average Duration | Interpretation |
|---|---:|---:|---:|---:|---|
| State 0 | 69.0% | 447 ppm | 28 lux | 15.7 hours | Empty / inactive |
| State 1 | 12.4% | 652 ppm | 210 lux | 67 minutes | Transition |
| State 2 | 18.6% | 1,170 ppm | 400 lux | 3.1 hours | Occupied / active |

These meanings are interpretations based on the learned observation patterns, not predefined labels used during training.

### Evaluation using Occupancy Labels

After training, the most likely hidden state at each time step is compared with the true `Occupancy` label:

| Learned State | Empty Observations | Occupied Observations | Occupied Percentage |
|---|---:|---:|---:|
| State 0 | 5,577 | 45 | 0.8% |
| State 1 | 569 | 441 | 43.7% |
| State 2 | 268 | 1,243 | 82.3% |

State 0 is strongly associated with empty-room conditions, while State 2 is mostly associated with occupied conditions. State 1 captures mixed or transitional behavior.

## Different Initializations

The notebook also compares the manual initialization with random initializations using different seeds. Since Baum–Welch can converge to local maxima and hidden-state numbering is arbitrary, the experiment reorders states by mean CO2 before comparing the learned parameters.

---

## Technologies Used

- Python
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- NetworkX (for the Markov Chain transition diagram)

## How to Run

1. Clone or download this repository.
2. Open the project notebook using Jupyter Notebook, JupyterLab, or Google Colab.
3. Install the required Python libraries if they are not already available.
4. Run the notebook cells in order.

Example installation:

```bash
pip install numpy pandas matplotlib networkx jupyter
```

**Note:** Make sure the datasets referenced by the notebooks are accessible in the execution environment. If a notebook loads data from an external URL, an internet connection may be required.

---

## Key Learning Outcomes

- Modeling sequential data with Markov Chains.
- Estimating and interpreting transition probability matrices.
- Computing multi-step transition probabilities.
- Finding and verifying stationary distributions.
- Performing absorbing Markov Chain analysis.
- Implementing a discrete Hidden Markov Model from scratch.
- Understanding Forward, Backward, Gamma, and Xi calculations.
- Training HMM parameters with the Baum–Welch algorithm.
- Evaluating unsupervised hidden-state discovery without using labels during training.

---

## Author

Add your name and contact information here.
