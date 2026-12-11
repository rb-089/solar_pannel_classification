"""Experiment settings. These defaults match the protocol described in the paper."""
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

# Order used in every table and figure.
MODEL_ORDER: List[str] = ["mobilenet_v3_small", "squeezenet1_1", "shufflenet_v2_x0_5"]

DISPLAY_NAMES = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "squeezenet1_1": "SqueezeNet 1.1",
    "shufflenet_v2_x0_5": "ShuffleNetV2 x0.5",
}

LATEX_NAMES = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "squeezenet1_1": "SqueezeNet 1.1",
    "shufflenet_v2_x0_5": "ShuffleNetV2~$\\times$0.5",
}

SHORT_NAMES = {
    "mobilenet_v3_small": "MbV3",
    "squeezenet1_1": "SqzN",
    "shufflenet_v2_x0_5": "ShfV2",
}


@dataclass
class Config:
    # data
    img_size: int = 224
    resize: int = 256
    split: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    split_seed: int = 42
    # training
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 20
    patience: int = 5
    seeds: List[int] = field(default_factory=lambda: [42])
    # benchmarking (CPU, batch size 1)
    warmup: int = 15
    runs: int = 100
    rounds: int = 3          # fp32 and INT8 are timed in alternating rounds
    mem_runs: int = 20
    # smoke test: limit batches per epoch / evaluation
    max_batches: Optional[int] = None

    def to_dict(self):
        return asdict(self)
