# Gradient Boosting for DashAI

dashai-gbdt adds four gradient boosting libraries to DashAI: XGBoost, LightGBM, CatBoost and PerpetualBooster. Each library gives one model for tabular classification and one for regression, configured from DashAI's forms and tunable with DashAI's optimizers.

## Included components

| Component | Display name | Task | Library |
| --- | --- | --- | --- |
| `XGBoostClassifier` | XGBoost classifier | Tabular classification | [XGBoost](https://github.com/dmlc/xgboost) `XGBClassifier` |
| `XGBoostRegression` | XGBoost regression | Regression | [XGBoost](https://github.com/dmlc/xgboost) `XGBRegressor` |
| `LightGBMClassifier` | LightGBM classifier | Tabular classification | [LightGBM](https://github.com/lightgbm-org/LightGBM) `LGBMClassifier` |
| `LightGBMRegression` | LightGBM regression | Regression | [LightGBM](https://github.com/lightgbm-org/LightGBM) `LGBMRegressor` |
| `CatBoostClassifier` | CatBoost classifier | Tabular classification | [CatBoost](https://github.com/catboost/catboost) `CatBoostClassifier` |
| `CatBoostRegression` | CatBoost regression | Regression | [CatBoost](https://github.com/catboost/catboost) `CatBoostRegressor` |
| `PerpetualClassifier` | Perpetual classifier | Tabular classification | [PerpetualBooster](https://github.com/perpetual-ml/perpetual) `PerpetualClassifier` |
| `PerpetualRegression` | Perpetual regression | Regression | [PerpetualBooster](https://github.com/perpetual-ml/perpetual) `PerpetualRegressor` |

The classifiers return class probabilities, as DashAI's classification metrics and reports expect. Categorical columns are one hot or label encoded by DashAI before training, as for the built in scikit-learn models.

## Requirements

- DashAI 0.11.0 or newer.
- XGBoost and LightGBM already come with DashAI. Installing the plugin downloads CatBoost (about 100 MB on Windows, 97 MB on Linux and 29 MB on macOS, plus the small graphviz package) and PerpetualBooster (about 1 MB). There are no model weights to download.
- Every model trains on the CPU. XGBoost and CatBoost can also train on an NVIDIA GPU: their `device` field lists the GPUs that DashAI's PyTorch sees, which needs a CUDA build of PyTorch, and starts on the first GPU when there is one. On macOS the field offers only the CPU, since PyTorch has no CUDA build there.
- LightGBM and PerpetualBooster always train on the CPU and have no `device` field. GPU training of LightGBM needs a LightGBM build compiled with GPU or CUDA support, which the LightGBM wheels on PyPI do not include, and is not offered by this plugin yet.

## Installation

Install the plugin from the Plugins page in DashAI, or install it into the Python environment that runs DashAI and restart DashAI:

```
pip install dashai-gbdt
```

## References

Papers:

1. Tianqi Chen and Carlos Guestrin. XGBoost: A Scalable Tree Boosting System. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), pages 785 to 794, 2016. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785). BibTeX from the `CITATION` file of [dmlc/xgboost](https://github.com/dmlc/xgboost).

```bibtex
@inproceedings{Chen:2016:XST:2939672.2939785,
 author = {Chen, Tianqi and Guestrin, Carlos},
 title = {{XGBoost}: A Scalable Tree Boosting System},
 booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
 series = {KDD '16},
 year = {2016},
 isbn = {978-1-4503-4232-2},
 location = {San Francisco, California, USA},
 pages = {785--794},
 numpages = {10},
 url = {http://doi.acm.org/10.1145/2939672.2939785},
 doi = {10.1145/2939672.2939785},
 acmid = {2939785},
 publisher = {ACM},
 address = {New York, NY, USA},
 keywords = {large-scale machine learning},
}
```

2. Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye and Tie-Yan Liu. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. In Advances in Neural Information Processing Systems 30 (NIPS 2017), pages 3149 to 3157, 2017. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). The reference paper of [lightgbm-org/LightGBM](https://github.com/lightgbm-org/LightGBM); BibTeX from the NeurIPS proceedings.

```bibtex
@inproceedings{NIPS2017_6449f44a,
 author = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {I. Guyon and U. Von Luxburg and S. Bengio and H. Wallach and R. Fergus and S. Vishwanathan and R. Garnett},
 pages = {},
 publisher = {Curran Associates, Inc.},
 title = {LightGBM: A Highly Efficient Gradient Boosting Decision Tree},
 url = {https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf},
 volume = {30},
 year = {2017}
}
```

3. Liudmila Prokhorenkova, Gleb Gusev, Aleksandr Vorobev, Anna Veronika Dorogush and Andrey Gulin. CatBoost: unbiased boosting with categorical features. In Advances in Neural Information Processing Systems 31 (NeurIPS 2018), 2018. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html), [arXiv:1706.09516](https://arxiv.org/abs/1706.09516). BibTeX from the NeurIPS proceedings.

```bibtex
@inproceedings{NEURIPS2018_14491b75,
 author = {Prokhorenkova, Liudmila and Gusev, Gleb and Vorobev, Aleksandr and Dorogush, Anna Veronika and Gulin, Andrey},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {S. Bengio and H. Wallach and H. Larochelle and K. Grauman and N. Cesa-Bianchi and R. Garnett},
 pages = {},
 publisher = {Curran Associates, Inc.},
 title = {CatBoost: unbiased boosting with categorical features},
 url = {https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf},
 volume = {31},
 year = {2018}
}
```

4. Anna Veronika Dorogush, Vasily Ershov and Andrey Gulin. CatBoost: gradient boosting with categorical features support. Workshop on ML Systems at NIPS 2017. [Paper](http://learningsys.org/nips17/assets/papers/paper_11.pdf). Listed as a reference paper of [catboost/catboost](https://github.com/catboost/catboost); no official BibTeX is published.

Code and documentation:

- Perpetual ML (Mutlu Simsek, Serkan Korkmaz and Pieter Pel). PerpetualBooster, a self generalizing gradient boosting machine that needs no hyperparameter optimization. GitHub, 2024. https://github.com/perpetual-ml/perpetual. Its paper is still in progress, so there is no BibTeX yet; the algorithm is introduced in [How Perpetual works](https://perpetual-ml.github.io/perpetual/architecture.html#how-perpetual-works).
- XGBoost documentation: https://xgboost.readthedocs.io
- LightGBM documentation: https://lightgbm.readthedocs.io
- CatBoost documentation: https://catboost.ai/docs

## Parameters

The classifier and the regression of each library share one schema, so each table covers both components. Defaults follow each library, and every seed is an explicit number that starts at 0. Every field except the seeds, the device and LightGBM's subsample frequency can be handed to DashAI's optimizers.

### `XGBoostClassifier` and `XGBoostRegression`

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `n_estimators` | integer | 100 | 1 to 10000 | Number of boosting rounds, one tree per round and class. |
| `max_depth` | integer | 6 | 1 to 20 | Maximum depth of each tree. |
| `learning_rate` | float | 0.3 | greater than 0, at most 1 | Shrinkage applied to each new tree (eta). |
| `subsample` | float | 1 | greater than 0, at most 1 | Fraction of rows sampled for each tree. |
| `colsample_bytree` | float | 1 | greater than 0, at most 1 | Fraction of columns sampled for each tree. |
| `min_child_weight` | float | 1 | 0 to 1000 | Minimum sum of instance weight needed in a child. |
| `gamma` | float | 0 | 0 to 100 | Minimum loss reduction needed to split a leaf. |
| `reg_alpha` | float | 0 | 0 to 1000 | L1 regularization on leaf weights. |
| `reg_lambda` | float | 1 | 0 to 1000 | L2 regularization on leaf weights. |
| `random_state` | integer | 0 | at least 0 | Seed for row and column sampling. |
| `device` | choice | first detected GPU, else CPU | `CPU` or a detected GPU | Device the model runs on. |

### `LightGBMClassifier` and `LightGBMRegression`

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `n_estimators` | integer | 100 | 1 to 10000 | Number of boosting rounds, one tree per round and class. |
| `learning_rate` | float | 0.1 | greater than 0, at most 1 | Shrinkage applied to each new tree. |
| `num_leaves` | integer | 31 | 2 to 131072 | Maximum number of leaves in each tree. |
| `max_depth` | integer | -1 | -1 to 64 | Maximum depth of each tree. -1 means no limit. |
| `min_child_samples` | integer | 20 | 1 to 100000 | Minimum number of rows in a leaf. |
| `subsample` | float | 1 | greater than 0, at most 1 | Fraction of rows sampled for each tree. It only has an effect when the subsample frequency is above 0. |
| `subsample_freq` | integer | 0 | 0 to 1000 | Draw a new row subsample every this many rounds. 0 turns row subsampling off. |
| `colsample_bytree` | float | 1 | greater than 0, at most 1 | Fraction of columns sampled for each tree. |
| `reg_alpha` | float | 0 | 0 to 1000 | L1 regularization on leaf weights. |
| `reg_lambda` | float | 0 | 0 to 1000 | L2 regularization on leaf weights. |
| `random_state` | integer | 0 | at least 0 | Seed for row and column sampling. |

### `CatBoostClassifier` and `CatBoostRegression`

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `iterations` | integer | 1000 | 1 to 10000 | Number of boosting iterations, one tree each. |
| `learning_rate` | float, optional | empty | greater than 0, at most 1, or empty | Shrinkage applied to each new tree. Leave it empty to let CatBoost pick it from the data. |
| `depth` | integer | 6 | 1 to 16 | Depth of each symmetric tree. |
| `l2_leaf_reg` | float | 3 | 0 to 1000 | L2 regularization on leaf values. |
| `random_seed` | integer | 0 | at least 0 | Seed for the random parts of training. |
| `device` | choice | first detected GPU, else CPU | `CPU` or a detected GPU | Device the model runs on. |

### `PerpetualClassifier` and `PerpetualRegression`

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `budget` | float | 0.5 | greater than 0, at most 5 | How much the model may learn. Start at 0.5 and raise it toward 1.0 for more accuracy and longer training. |
| `seed` | integer | 0 | at least 0 | Seed for the random parts of training. |

## Development

Run the tests and build the package from the plugin repository in its own virtual environment, never in DashAI's (Windows commands shown):

```
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
uv build
```

The tests train every model on small scikit-learn datasets on the CPU and never use a GPU.

## License

The plugin code is released under the MIT license, see LICENSE.

The dependencies whose license differs from MIT:

- [XGBoost](https://github.com/dmlc/xgboost) (`xgboost`): Apache License 2.0.
- [CatBoost](https://github.com/catboost/catboost) (`catboost`): Apache License 2.0.
- [PerpetualBooster](https://github.com/perpetual-ml/perpetual) (`perpetual`): Apache License 2.0.
- [NumPy](https://github.com/numpy/numpy) (`numpy`): BSD 3 Clause license; its wheels also bundle code under the 0BSD, MIT, Zlib and CC0 1.0 licenses.

[LightGBM](https://github.com/lightgbm-org/LightGBM) (`lightgbm`) and graphviz (`graphviz`, installed with CatBoost) are MIT licensed.
