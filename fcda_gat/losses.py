from __future__ import annotations

import torch
from torch import Tensor


def curve_loss(
    prediction: Tensor,
    target: Tensor,
    curve_ptr: Tensor,
    monotonic_weight: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    data_terms = []
    penalties = []
    for start, end in zip(curve_ptr[:-1].tolist(), curve_ptr[1:].tolist()):
        data_terms.append(torch.mean((prediction[start:end] - target[start:end]) ** 2))
        if end - start > 1:
            violations = torch.relu(prediction[start:end - 1] - prediction[start + 1:end])
            penalties.append(torch.mean(violations ** 2))
    if not data_terms:
        raise ValueError("curve_ptr does not describe any curves")
    # Give each independent microstructure equal weight even when it has 4 rather
    # than 5 field points.
    data_loss = torch.stack(data_terms).mean()
    monotonic_loss = torch.stack(penalties).mean() if penalties else prediction.new_zeros(())
    total = data_loss + monotonic_weight * monotonic_loss
    return total, {"data": data_loss.detach(), "monotonic": monotonic_loss.detach()}
