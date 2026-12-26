# p_values

## Overview

p-values computed outside a single test: from simulations under the null hypothesis, and adjusted for multiple comparisons.

## Components

| Component | Description |
|-----------|-------------|
| [monte_carlo.py](./monte_carlo.py) | `MonteCarloPValue`, p-values of statistics against statistics simulated under the null hypothesis. |
| [adjustment.py](./adjustment.py) | `PValueAdjustment`, corrections of p-values for multiple comparisons. |
