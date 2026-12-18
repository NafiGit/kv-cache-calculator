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


## Run output

```text
layers=32 head_dim=128 (one sequence)
kv_heads    seq dtype          bytes      GiB
      32   4096  fp16  2,147,483,648    2.000
      32   4096  int8  1,073,741,824    1.000
      32  32768  fp16 17,179,869,184   16.000
      32  32768  int8  8,589,934,592    8.000
       8   4096  fp16    536,870,912    0.500
       8   4096  int8    268,435,456    0.250
       8  32768  fp16  4,294,967,296    4.000
       8  32768  int8  2,147,483,648    2.000
```

![Demo output](screenshot.png)

Article: https://blogllm.com/p/what-is-kv-cache
