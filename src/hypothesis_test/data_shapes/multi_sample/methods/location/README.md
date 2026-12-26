# location

## Overview

Tests of whether several samples are centered alike.

## Components

| Component | Description |
|-----------|-------------|
| [one_way_anova.py](./one_way_anova.py) | `OneWayAnova`, whether the means are equal, by Welch's or Fisher's F-test. |
| [alexander_govern.py](./alexander_govern.py) | `AlexanderGovern`, whether the means are equal, for unbalanced variances and sizes. |
| [kruskal_wallis.py](./kruskal_wallis.py) | `KruskalWallis`, whether the samples come from one distribution, from ranks. |
| [friedman.py](./friedman.py) | `Friedman`, whether repeated measures come from one distribution, from ranks within subjects. |
