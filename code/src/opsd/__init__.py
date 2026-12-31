from .set_projection import (
    ProjectionResult,
    project_nearest_permutation,
    static_lex_permutation,
)

__all__ = [
    "ProjectionResult",
    "project_nearest_permutation",
    "static_lex_permutation",
]

try:
    from .loss import (
        SequenceOPSDLossOutput,
        build_calibrated_target_log_probs,
        compute_sequence_opsd_loss,
        compute_token_reverse_kl,
    )

    __all__.extend(
        [
            "SequenceOPSDLossOutput",
            "build_calibrated_target_log_probs",
            "compute_sequence_opsd_loss",
            "compute_token_reverse_kl",
        ]
    )
except ImportError:
    pass
