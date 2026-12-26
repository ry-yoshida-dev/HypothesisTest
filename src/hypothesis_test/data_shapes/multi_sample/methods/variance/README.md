# variance

## Overview

Tests of whether several populations have equal variances.

## Components

| Component | Description |
|-----------|-------------|
| [center.py](./center.py) | `Center`, the center from which the tests measure deviations. |
| [levene/](./levene/README.md) | `Levene`, from an F-test on the deviations from each center. |
| [bartlett/](./bartlett/README.md) | `Bartlett`, for normal populations. |
| [fligner_killeen/](./fligner_killeen/README.md) | `FlignerKilleen`, from the ranks of the deviations, the most robust to non-normality. |
