def pool(hidden, attention_mask, pooling: str):
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    if pooling == "max":
        hidden = hidden.masked_fill(attention_mask.unsqueeze(-1) == 0, float("-inf"))
        return hidden.max(1).values
    raise ValueError(f"Unknown pooling: {pooling}")