import torch
import torch.nn as nn


class CodebookAttentionFusion(nn.Module):
    def __init__(self, dim=256, hidden=64, out_scale=0.5):
        super().__init__()
        self.register_buffer("out_scale", torch.tensor(float(out_scale)))
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.score[2].weight)
        nn.init.zeros_(self.score[2].bias)
        self.last_weights = None  # (N, S, K) from the latest forward pass, for analysis only

    def forward(self, tokens):
        logits = self.score(self.norm(tokens)).squeeze(-1)           # N, S, K
        weights = torch.softmax(logits.float(), dim=-1).to(tokens.dtype)
        self.last_weights = weights.detach()
        return self.out_scale.to(tokens.dtype) * (weights.unsqueeze(-1) * tokens).sum(dim=2)


def attach_token_fusion(pixellm_model, dim=None):
    inner = pixellm_model.get_model()
    ref = next(inner.text_hidden_fcs.parameters())
    dim = dim or inner.text_hidden_fcs[0][2].out_features
    k = getattr(pixellm_model, "seg_token_num", 3)
    out_scale = float(sum(float(w) for w in pixellm_model.multiseg_scalar[:k]))  # 3 x 1/6 = 0.5 in the released model
    inner.token_fusion = CodebookAttentionFusion(dim, out_scale=out_scale).to(device=ref.device, dtype=ref.dtype)
    return inner.token_fusion
