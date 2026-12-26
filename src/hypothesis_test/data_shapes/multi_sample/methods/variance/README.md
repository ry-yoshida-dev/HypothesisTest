# variance

## Overview

Tests of whether several populations have equal variances.

## Components

| Component | Description |
|-----------|-------------|
| [levene.py](./levene.py) | `Levene`, from an F-test on the deviations from each center. |
| [bartlett.py](./bartlett.py) | `Bartlett`, for normal populations. |
| [fligner_killeen.py](./fligner_killeen.py) | `FlignerKilleen`, from the ranks of the deviations, the most robust to non-normality. |
