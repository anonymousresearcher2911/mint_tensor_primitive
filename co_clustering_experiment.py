import sys
import os
from typing import Tuple
import random

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from co_clustering_trial import (co_clustering_trial, hypothesis_1_met,
                         hypothesis_2_met, hypothesis_3_met, hypothesis_4_met)
from MINT import processAll

def co_clustering_experiment(dataframe, list_of_sensors, subsequence_length, mplot_side_length, num_of_windows, b_prop,
               sensor_side_mat: str = "C", s: int = 3, dataframe_name: str = "Dataset",
               num_trials: int = 1,  hyp_1_threshold: float = 0.5, 
               hyp_2_threshold: float = 0.5, hyp_3_threshold: float = 0.5, hyp_4_threshold_in: float = 0.5, hyp_4_threshold_out: float = 0.70,
               diff_sample = False, sample_size = 100) -> Tuple[float, float, float, float, float]:
    """Run repeated co-clustering trials and report the frequency each hypothesis is met.

    Returns proportions (h1, h2, h3, h4, hlast, hAll) across num_trials.
    """
    hyp_1_count = 0
    hyp_2_count = 0
    hyp_3_count = 0
    hyp_4_count = 0
    all_hyp_count = 0
    last_three_hyp_count = 0

    trial_count = 0
    iterator = 0

    while trial_count < num_trials and iterator < num_trials * 10:
        print(f"Trial {trial_count}")
        try:
            if (diff_sample):
                list_of_sensors_sample = random.sample(list_of_sensors, sample_size)
                top_s_sensors, statistics, chosen_intervals, top_s_intervals, completely_random, mostly_random, mostly_normal = co_clustering_trial(
                    dataframe,
                    list_of_sensors_sample,
                    subsequence_length,
                    mplot_side_length,
                    num_of_windows,
                    b_prop,
                    sensor_side_mat,
                    s,
                    dataframe_name=f"{dataframe_name}",
                    trial_num = trial_count
                )
        
            else:
                top_s_sensors, statistics, chosen_intervals, top_s_intervals, completely_random, mostly_random, mostly_normal = co_clustering_trial(
                    dataframe,
                    list_of_sensors,
                    subsequence_length,
                    mplot_side_length,
                    num_of_windows,
                    b_prop,
                    sensor_side_mat,
                    s,
                    dataframe_name=f"{dataframe_name}",
                    trial_num = trial_count
                )

            hyp_1 = hypothesis_1_met(chosen_intervals, top_s_intervals, hyp_1_threshold)
            hyp_2 = hypothesis_2_met(top_s_sensors, statistics, completely_random, s, hyp_2_threshold)
            hyp_3 = hypothesis_3_met(statistics, hyp_3_threshold)
            hyp_4 = hypothesis_4_met(statistics, hyp_4_threshold_in, hyp_4_threshold_out)

            print(f"Hypothesis 1: {hyp_1}")
            print(f"Hypothesis 2: {hyp_2}")
            print(f"Hypothesis 3: {hyp_3}")
            print(f"Hypothesis 4: {hyp_4}")

            with open(f"{dataframe_name.replace(' ', '_')}_trial_results.txt", "a") as f:
                f.write(f"Trial {trial_count} Results:\n")
                f.write(f"Hypothesis 1: {hyp_1}\n")
                f.write(f"Hypothesis 2: {hyp_2}\n")
                f.write(f"Hypothesis 3: {hyp_3}\n")
                f.write(f"Hypothesis 4: {hyp_4}\n\n")
                f.write(f"Hypothesis 1 Count: {hyp_1_count}\n")
                f.write(f"Hypothesis 2 Count: {hyp_2_count}\n")
                f.write(f"Hypothesis 3 Count: {hyp_3_count}\n")
                f.write(f"Hypothesis 4 Count: {hyp_4_count}\n")
                f.write(f"Last Three Hypotheses Count: {last_three_hyp_count}\n")
                f.write(f"All Hypotheses Count: {all_hyp_count}\n\n")

            if hyp_1:
                hyp_1_count += 1
            if hyp_2:
                hyp_2_count += 1
            if hyp_3:
                hyp_3_count += 1
            if hyp_4:
                hyp_4_count += 1
            if hyp_2 and hyp_3 and hyp_4:
                last_three_hyp_count += 1
            if hyp_1 and hyp_2 and hyp_3 and hyp_4:
                all_hyp_count += 1

            trial_count +=1
        except Exception as e:
            print(f"Trial {trial_count} failed with exception: {e}")
            continue
        finally:
            iterator += 1
    
    if iterator >= num_trials * 10:
        print(f"Experiment terminated after {iterator} iterations due to excessive failures.")

    return (
        hyp_1_count / num_trials,
        hyp_2_count / num_trials,
        hyp_3_count / num_trials,
        hyp_4_count / num_trials,
        last_three_hyp_count / num_trials,
        all_hyp_count / num_trials,
    )


__all__ = ["co_clustering_experiment"]
