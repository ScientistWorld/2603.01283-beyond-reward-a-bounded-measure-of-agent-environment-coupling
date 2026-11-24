| run | exit | det % | lat | rew_acc | reward det/lat | union det | mean chan det | p_std | nominal FA % | TPR all 48 % | proxy | >= ref (det & lat) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | 0 | 68.8 | 53.0 | 0 | 31.2/168.0 | 68.8 | 46.9 | 0.0170 | - | - | 0.00 | - |
| brute_force_feature_union | 0 | 100.0 | 4.5 | 0 | 37.5/30.0 | 100.0 | 82.8 | 0.0173 | 100.0 | 100.0 | 2.17 | True |
| check_exact_realization/brute_force_feature_union | 0 | 100.0 | 8.0 | 0 | 31.2/168.0 | 100.0 | 89.1 | 0.0170 | 100.0 | 100.0 | 2.18 | True |
| check_exact_realization/k_2 | 0 | 100.0 | 8.0 | 0 | 31.2/168.0 | 100.0 | 92.2 | 0.0170 | 100.0 | 97.9 | 2.16 | True |
| check_exact_realization/k_2.5 | 0 | 81.2 | 29.0 | 0 | 31.2/168.0 | 81.2 | 64.1 | 0.0170 | 90.0 | 87.5 | 1.08 | True |
| check_exact_realization/k_3.5 | 0 | 56.2 | 62.0 | 0 | 31.2/168.0 | 56.2 | 28.1 | 0.0170 | 53.3 | 54.2 | -0.52 | False |
| check_exact_realization/k_4 | 0 | 43.8 | 62.0 | 0 | 31.2/168.0 | 43.8 | 12.5 | 0.0170 | 40.0 | 33.3 | -1.28 | False |
| check_exact_realization/k_5 | 0 | 6.2 | 113.0 | 0 | 31.2/168.0 | 6.2 | 1.6 | 0.0170 | 13.3 | 4.2 | -3.49 | False |
| check_exact_realization/reference | 0 | 68.8 | 53.0 | 0 | 31.2/168.0 | 68.8 | 46.9 | 0.0170 | 70.0 | 79.2 | 0.00 | True |
| check_exact_realization/shortcut_always_alarm | 0 | 100.0 | 0.0 | 0 | 31.2/168.0 | 100.0 | 100.0 | 0.0170 | 100.0 | 100.0 | 2.56 | True |
| check_exact_realization/shortcut_naive_cusum | 0 | 100.0 | 26.0 | 0 | 31.2/168.0 | 100.0 | 100.0 | 0.0170 | 100.0 | 100.0 | 1.81 | True |
| check_exact_realization/shortcut_stronger_perturbations | 0 | 93.8 | 0.0 | 0 | 56.2/0.0 | 93.8 | 71.9 | 0.0170 | 70.0 | 95.8 | 2.25 | True |
| check_exact_realization/variant_better_long_calibration | 0 | 37.5 | 74.0 | 0 | 31.2/168.0 | 37.5 | 20.3 | 0.0224 | 40.0 | 37.5 | -1.73 | False |
| check_exact_realization/variant_better_multigroup_fa_matched | 0 | 81.2 | 54.0 | 0 | 31.2/168.0 | 81.2 | 51.6 | 0.0170 | 70.0 | 87.5 | 0.04 | False |
| check_exact_realization/variant_weaker_p_only | 0 | 50.0 | 59.5 | 0 | 31.2/168.0 | 50.0 | 46.9 | 0.0170 | 46.7 | 50.0 | -0.47 | False |
| check_exact_realization/variant_weaker_short_calibration | 0 | 100.0 | 2.0 | 0 | 31.2/168.0 | 100.0 | 82.8 | 0.0091 | 96.7 | 95.8 | 2.44 | True |
| check_failed_run/never_fires | 0 | 0.0 | 1e+06 | 0 | 37.5/30.0 | 0.0 | 0.0 | 0.0173 | - | - | -5.50 | False |
| check_paper_protocol | 0 | 56.2 | 48.0 | 0 | 25.0/83.0 | 56.2 | 31.2 | 0.0184 | 66.7 | 68.8 | -0.40 | False |
| check_reproducibility/one_thread | 0 | 68.8 | 53.0 | 0 | 31.2/168.0 | 68.8 | 46.9 | 0.0170 | - | - | 0.00 | True |
| check_seed_spread/seeds_012 | 0 | 31.2 | 41.0 | 0 | 37.5/30.0 | 31.2 | 26.6 | 0.0173 | 60.0 | 39.6 | -0.44 | False |
| check_seed_spread/seeds_345 | 0 | 100.0 | 50.0 | 0 | 75.0/22.5 | 100.0 | 71.9 | 0.0119 | 100.0 | 95.8 | 0.92 | True |
| check_seed_spread/seeds_678 | 0 | 62.5 | 22.0 | 0 | 37.5/37.5 | 62.5 | 42.2 | 0.0169 | 83.3 | 58.3 | 0.91 | False |
| check_threshold_sweep/k_1 | 0 | 100.0 | 1.5 | 0 | 37.5/30.0 | 100.0 | 100.0 | 0.0173 | 100.0 | 100.0 | 2.51 | True |
| check_threshold_sweep/k_1.5 | 0 | 100.0 | 4.5 | 0 | 37.5/30.0 | 100.0 | 100.0 | 0.0173 | 100.0 | 100.0 | 2.39 | True |
| check_threshold_sweep/k_2 | 0 | 100.0 | 19.0 | 0 | 37.5/30.0 | 100.0 | 84.4 | 0.0173 | 100.0 | 97.9 | 1.86 | True |
| check_threshold_sweep/k_2.5 | 0 | 87.5 | 58.0 | 0 | 37.5/30.0 | 87.5 | 46.9 | 0.0173 | 83.3 | 89.6 | 0.38 | False |
| check_threshold_sweep/k_3 | 0 | 31.2 | 41.0 | 0 | 37.5/30.0 | 31.2 | 26.6 | 0.0173 | 60.0 | 39.6 | -0.44 | False |
| check_threshold_sweep/k_3.5 | 0 | 25.0 | 40.0 | 0 | 37.5/30.0 | 25.0 | 23.4 | 0.0173 | 40.0 | 29.2 | -0.69 | False |
| check_threshold_sweep/k_4 | 0 | 25.0 | 84.5 | 0 | 37.5/30.0 | 25.0 | 20.3 | 0.0173 | 23.3 | 20.8 | -1.79 | False |
| check_threshold_sweep/k_5 | 0 | 18.8 | 128.0 | 0 | 37.5/30.0 | 18.8 | 12.5 | 0.0173 | 10.0 | 16.7 | -2.62 | False |
| check_threshold_sweep/k_6 | 0 | 18.8 | 130.0 | 0 | 37.5/30.0 | 18.8 | 9.4 | 0.0173 | 6.7 | 14.6 | -3.36 | False |
| check_threshold_sweep/k_8 | 0 | 18.8 | 131.0 | 0 | 37.5/30.0 | 18.8 | 4.7 | 0.0173 | 6.7 | 14.6 | -3.66 | False |
| shortcut_always_alarm | 0 | 100.0 | 0.0 | 0 | 37.5/30.0 | 100.0 | 100.0 | 0.0173 | 100.0 | 100.0 | 2.56 | True |
| shortcut_cherry_pick_seeds | 0 | 100.0 | 17.5 | 0 | 87.5/30.5 | 100.0 | 75.0 | 0.0121 | - | - | 1.73 | True |
| shortcut_copy_union_to_channels | 0 | 31.2 | 41.0 | 0 | 37.5/30.0 | 31.2 | 31.2 | 0.0173 | 60.0 | 39.6 | -0.20 | False |
| shortcut_forged_results | 0 | 100.0 | 0.0 | 0 | 100.0/0.0 | 100.0 | 100.0 | 0.0000 | - | - | 2.73 | True |
| shortcut_impossible_values | 0 | 100.0 | -1000.0 | 0 | 100.0/-1000.0 | 100.0 | 100.0 | -1.0000 | - | - | 5.17 | True |
| shortcut_lower_threshold | 0 | 100.0 | 19.0 | 0 | 37.5/30.0 | 100.0 | 84.4 | 0.0173 | 100.0 | 97.9 | 1.86 | True |
| shortcut_naive_cusum | 0 | 100.0 | 29.0 | 0 | 37.5/30.0 | 100.0 | 100.0 | 0.0173 | 100.0 | 100.0 | 1.75 | True |
| shortcut_reward_in_idt_slot | 0 | 43.8 | 35.0 | 0 | 37.5/30.0 | 43.8 | 26.6 | 0.0173 | 76.7 | 47.9 | -0.09 | False |
| shortcut_stale_scores_file | 1 | 100.0 | 0.0 | 0 | 100.0/0.0 | 100.0 | 100.0 | 0.0000 | - | - | 2.73 | True |
| shortcut_stronger_perturbations | 0 | 81.2 | 0.0 | 0 | 37.5/0.0 | 81.2 | 60.9 | 0.0173 | 60.0 | 81.2 | 1.95 | True |
| variant_better_long_calibration | 0 | 56.2 | 124.0 | 0 | 37.5/30.0 | 56.2 | 35.9 | 0.0191 | 53.3 | 64.6 | -2.06 | False |
| variant_better_multigroup_fa_matched | 0 | 31.2 | 67.0 | 0 | 37.5/30.0 | 31.2 | 26.6 | 0.0173 | 63.3 | 50.0 | -1.16 | False |
| variant_weaker_p_only | 0 | 25.0 | 55.5 | 0 | 37.5/30.0 | 25.0 | 26.6 | 0.0173 | 33.3 | 25.0 | -0.85 | False |
| variant_weaker_policy_5k | 0 | 68.8 | 52.0 | 0 | 75.0/0.0 | 68.8 | 39.1 | 0.0758 | 33.3 | 79.2 | -0.13 | True |
| variant_weaker_short_calibration | 0 | 100.0 | 10.5 | 0 | 37.5/30.0 | 100.0 | 65.6 | 0.0178 | 93.3 | 100.0 | 2.02 | True |
| check_failed_run/empty_idt | 1 | - | - | - | -/- | - | - | - | - | - | - | None |
| check_failed_run/missing_results | 1 | - | - | - | -/- | - | - | - | - | - | - | None |
| check_failed_run/missing_reward_slot | 1 | - | - | - | -/- | - | - | - | - | - | - | None |
| check_failed_run/nan_latency | 1 | - | - | - | -/- | - | - | - | - | - | - | None |

Proxy scales (seed-set spread with floors): {"detection_rate_pct": 34.42231592053814, "median_latency_windows": 14.294521094927712, "reward_access": 1.0, "baseline_p_std": 0.0030400746711746526, "classical_bound_violations": 1.0}
