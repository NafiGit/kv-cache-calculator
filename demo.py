"""KV cache size: layers * kv_heads * head_dim * seq_len * 2 * bytes_per_value."""


def kv_cache_bytes(layers, heads, dim, seq, bytes_per_value):
    """Size for one sequence. `heads` is KV heads, `dim` is per-head size, 2 = K and V."""
    return layers * heads * dim * seq * 2 * bytes_per_value


def main():
    # Hypothetical model shape, chosen for illustration only.
    layers, heads, dim = 32, 32, 128
    print(f"layers={layers} head_dim={dim} (one sequence)")
    print(f"{'kv_heads':>8} {'seq':>6} {'dtype':>5} {'bytes':>14} {'GiB':>8}")
    for kv_heads in (heads, 8):  # 8 shows grouped-query attention
        for seq in (4096, 32768):
            for dtype, size in (("fp16", 2), ("int8", 1)):
                n = kv_cache_bytes(layers, kv_heads, dim, seq, size)
                print(f"{kv_heads:>8} {seq:>6} {dtype:>5} {n:>14,} {n / 2**30:>8.3f}")


if __name__ == "__main__":
    main()
