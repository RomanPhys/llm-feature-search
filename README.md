# LLM-assisted feature search on bank transactions

[Русская версия](README.ru.md)

Built for a selection task at MIPT / Sber (Department of AI Mathematics, task 10). The idea is to let an LLM propose transaction features for LightGBM on [Rosbank Churn](https://huggingface.co/datasets/dllllb/rosbank-churn) (5,000 labeled clients, 490,513 transactions) and test whether any gain comes from the LLM itself or just from trying more candidates.

## Setup

Instead of generating arbitrary Python code, every candidate comes from a small feature grammar: an aggregation (`count`, `sum`, `mean`, `std`, `max`, days since last op, active days, distinct MCCs), a lookback window ending at the prediction cutoff (so no future leakage), a filter (MCC group, code list, or categorical value), and an optional normalization.

Claude only saw the task description and field schema ([llm/prompt.md](llm/prompt.md)) - no transaction rows and no labels. Invalid proposals are filtered out automatically, and the generated set is saved in [llm/features_churn.json](llm/features_churn.json).

All three candidate sources share the same data split, base feature set `F0`, LightGBM model, candidate budget, and selection rule:
- `random_raw` - samples from the grammar using frequent raw MCC codes and categorical values.
- `random_groups` - same, but uses semantic MCC groups proposed by the LLM.
- `llm` - lets the LLM pick features within the same grammar and groups.

I test two selection rules: `naive` (keep anything with positive val ROC-AUC gain, as in CAAFE) and `strict` (require significance under paired bootstrap + Holm correction), with a single final check on the held-out test split.

## Run 1 and what I fixed

On the first run (weak `F0` of 15 general aggregates, 0.702 test ROC-AUC, 3 seeds), two LLM features passed `strict` and added +0.037 ROC-AUC on test (95% CI [+0.017, +0.058]). Both tracked card top-ups (recency and amount trend - basically whether salary stopped landing on the card).

The problem was that this comparison wasn't actually fair:
- `F0` didn't have top-up features at all, so the LLM was picking up low-hanging fruit.
- `random_groups` lacked operation-type filters, which is exactly where the top-up signal lived.
- Under `naive`, variance across 3 seeds was huge (`+0.002` to `+0.079` for `random_raw`).

I updated the code to use a stronger `F0` (including operation-type shares), matched filters across both random controls, and bumped the setup to 10 seeds. Results for Run 2 aren't logged here yet.

## Running it

Easiest way is Google Colab (~15-25 min for the full notebook):

```bash
pip install -r requirements.txt
python tests/test_core.py
```

Open [notebooks/llm_feature_search.ipynb](notebooks/llm_feature_search.ipynb) and run all cells. By default it uses the saved JSON proposals; there is also an optional cell for querying any OpenAI-compatible API if you want fresh candidates. More details on the grammar and Run 1 seed breakdowns are in [README.ru.md](README.ru.md).
