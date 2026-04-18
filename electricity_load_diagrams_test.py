"""
Co-clustering experiment on the Electricity Load Diagrams 2011-2014 dataset.

To run this script:
  1. Download the dataset from
     https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
  2. Place the 'electricityloaddiagrams20112014' folder as a top-level subfolder
     in datasets_and_dataloaders/
  3. Run: python electricity_load_diagrams_test.py
"""

import os
import sys
import pyscamp

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import numpy as np
import random
import pandas as pd
random.seed(42)
np.random.seed(42)

from co_clustering_experiment import co_clustering_experiment
from datasets_and_dataloaders.dataloader import load_electricity_data


if __name__ == '__main__':
    print("Initiating Electricity Load Diagrams experiment...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'datasets_and_dataloaders', 'electricityloaddiagrams20112014', 'LD2011_2014.txt')
    df = load_electricity_data(data_path)

    # Convert comma-decimal values to floats and convert from 15-min to hourly units
    df = df.assign(
        **{
            col: pd.to_numeric(
                df[col].astype(str).str.replace(",", ".", regex=False),
                errors="coerce"
            ).div(4)
            for col in df.columns if col != "timestamps"
        }
    )

    subsequenceLength = 95

    col_list = [c for c in df.columns if c != "timestamps"]
    exclude = []

    # Filter out sensors with NaNs in their raw series or in their Mplot
    print("filtering sensors...")
    for idx, sensor_name in enumerate(col_list):
        print("Processing sensor:", sensor_name)
        series = df[sensor_name].to_numpy().astype(np.float32)

        if np.isnan(series).any():
            exclude.append(idx)
            print(sensor_name + " excluded due to NaNs in SEQUENCE")
            continue

        mplot = pyscamp.abjoin_matrix(
            series, series, subsequenceLength,
            mheight=418, mwidth=418, threshold=-1
        )

        if np.isnan(mplot).any():
            print(sensor_name + " excluded due to NaNs in Mplot")
            exclude.append(idx)

    old_len = len(col_list)
    col_list = [col for i, col in enumerate(col_list) if i not in exclude]
    new_len = len(col_list)
    with open("electricity_exclude.txt", "w") as f:
        f.write(f"Old length: {old_len}\n")
        f.write(f"New length: {new_len}\n")

    # Run the experiment for 50 trials and print the resulting proportions
    h1, h2, h3, h4, hlast, hAll = co_clustering_experiment(
        df,
        col_list,
        subsequenceLength,
        418,
        103,
        0.15,
        sensor_side_mat="C",
        s=6,
        dataframe_name="Electricity Load Diagrams 2011-2014",
        num_trials=50,
    )

    print("RESULTS")
    print(f"Hypothesis 1 Frequency: {h1}")
    print(f"Hypothesis 2 Frequency: {h2}")
    print(f"Hypothesis 3 Frequency: {h3}")
    print(f"Hypothesis 4 Frequency: {h4}")
    print(f"Last Three Hypotheses Frequency: {hlast}")
    print(f"All Hypotheses Frequency: {hAll}")
