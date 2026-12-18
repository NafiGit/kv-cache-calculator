# KV cache calculator

Computes `layers * heads * dim * seq * 2 * bytes`. `heads` is the number of KV heads, `dim` the size per head, and 2 covers keys and values. The result is for one sequence; multiply by the number of sequences for a batch. The model shape is hypothetical, and the figures are arithmetic, not measurements.

BlogLLM article: <ARTICLE_LINK>

## Run

Python 3, standard library only. From this folder:

```sh
python3 demo.py
python3 test_demo.py
```

## Actual output

```text
<PASTE OUTPUT OF python3 demo.py>
```

## Sources

- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- GQA (grouped-query attention): https://arxiv.org/abs/2305.13245
