from ..benchmark import BenchmarkMeta

from .papillon_data import Papillon
from .papillon_program import PAPILLON
from .papillon_utils import compute_overall_score, compute_overall_score_with_feedback

benchmark = [
    BenchmarkMeta(
        Papillon,
        [
            # qwen_mipro_program,
            # llama_mipro_program,
            PAPILLON(untrusted_model=None),
        ],
        compute_overall_score,
        metric_with_feedback=compute_overall_score_with_feedback,
    )
]