# disaster_tweets
Kaggle disaster tweets pytorch learning

## Linting

This project uses `ruff` for lightweight Python linting.

Run the linter:

```bash
uv run ruff check .
```

Auto-fix simple issues:

```bash
uv run ruff check . --fix
```

For now, linting ignores notebooks and output folders so the feedback stays focused on the `.py` files.
