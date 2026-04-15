# Memory-Enhanced Dynamic Reward Shaping (MEDS)

Python package implementing **MEDS** for RL with LLMs: cluster-size-based shaping on incorrect rollouts (see Liu et al., arXiv:2604.11297). Behavior is aligned with the OpenMOSS reference (`recipe/meds/layer_logits_utils.py` in the upstream VERL recipe).

## Install

```bash
pip install .
```

Optional PyTorch extra: `pip install ".[torch]"`.

## Use

- Build the default 14-D logic feature from layer logits with `preprocess_layer_logits` or `MEDSRewardShaper._preprocess`.
- For incorrect samples: query penalty from history (`shaped_reward` or `query_penalties_batch`), then append features with `commit_incorrect` / `commit_incorrect_batch` so HDBSCAN state updates **after** the step matches the reference trainer.

## Develop

```bash
pip install -e ".[dev]"
ruff check meds tests
mypy meds
pytest tests/ -v
```

CI runs the same checks on Python 3.10 and 3.12.
