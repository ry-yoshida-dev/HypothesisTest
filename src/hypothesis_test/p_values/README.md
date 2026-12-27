# p_values

## Overview

p-values computed outside a single test: from simulations under the null hypothesis, and adjusted for multiple comparisons.

## Components

| Component | Description |
|-----------|-------------|
| [monte_carlo_calculator.py](./monte_carlo_calculator.py) | `MonteCarloPValueCalculator`, p-values of statistics against statistics simulated under the null hypothesis. |
| [extreme_counts.py](./extreme_counts.py) | `ExtremeCounts`, the counts of simulated statistics at or beyond the observed ones. |
| [adjustment.py](./adjustment.py) | `PValueAdjustment`, corrections of p-values for multiple comparisons. |
