"""Live BF16 cache round trip on both allocated workers' devices."""

import torch

from vllm_omni.diffusion.models.taomate_r1.condition_kv import R1ConditionKVCache


class Staging:
    def __init__(self, device):
        self.rows = torch.empty((5, 2, 16421, 28, 128), dtype=torch.bfloat16, device=device)

    def condition_views(self, layer):
        return self.rows[layer].unbind(0)


def check(device):
    staging = Staging(device)
    settings = dict(
        phases=4,
        num_layers=5,
        capacity_rows=16640,
        heads=28,
        head_dim=128,
        dtype=torch.bfloat16,
        device=device,
        host_quantization="none",
    )
    host, split = R1ConditionKVCache(**settings), R1ConditionKVCache(**settings, host_layers=2)
    overlap = R1ConditionKVCache(**settings, host_layers=2, overlap_d2d=True)
    for cache in (host, split, overlap):
        assert cache.claim("request", 16421)
    source = []
    for phase in range(4):
        source.append(staging.rows.normal_().clone())
        for cache in (host, split, overlap):
            cache.store("request", phase, staging)
    for phase in [3, 0, 2, 1, 0]:
        for cache in (host, split, overlap):
            staging.rows.fill_(float("nan"))
            cache.restore("request", phase, staging)
            for layer in range(5):
                cache.wait_layer(layer)
                assert torch.equal(staging.rows[layer].view(torch.int16), source[phase][layer].view(torch.int16))
    # Read on compute immediately after each wait without a host barrier.
    checks = []
    for phase in (0, 3, 1, 2, 2, 1, 3, 0):
        staging.rows.fill_(float("nan"))
        overlap.restore("request", phase, staging)
        for layer in range(5):
            overlap.wait_layer(layer)
            checks.append((staging.rows[layer].view(torch.int16) == source[phase][layer].view(torch.int16)).all())
    assert torch.stack(checks).all().item()
    # Release with unconsumed layers, then reclaim.
    overlap.restore("request", 0, staging)
    overlap.wait_layer(0)
    for cache in (overlap, split, host):
        cache.release("request")
        assert cache.claim("new", 16421) and not cache.ready("new", 0)
        cache.release("new")
    print(f"device={device} overlap, split and host BF16 cache exact, 4 phases, release/reclaim OK")


if __name__ == "__main__":
    torch.manual_seed(9111)
    assert torch.cuda.device_count() == 2
    for index in range(2):
        with torch.cuda.device(index):
            check(torch.device("cuda", index))
