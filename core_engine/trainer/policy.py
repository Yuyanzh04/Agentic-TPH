from __future__ import annotations

from dataclasses import dataclass

from core_engine.trainer.state import RetrainDecision, RetrainMode


@dataclass(frozen=True, slots=True)
class RetrainContext:
    eligible_total: int
    eligible_new: int
    usable_checkpoint: bool
    counts_available: bool = True
    explicit_train: bool = False
    force_full: bool = False
    data_contract_changed: bool = False
    full_retrain_due: bool = False
    full_ratio_threshold: float = 0.50


class RetrainPolicy:
    """Decide between reusing the current checkpoint (`REUSE`) and retraining in full (`FULL`).

    Continual updates either reuse the validated active checkpoint when newly
    admitted pairs stay below `full_ratio_threshold` with an unchanged data
    contract, or retrain end-to-end from the pretrained protein language model
    backbone once the threshold is reached or a full retrain is requested.
    """

    def decide(self, context: RetrainContext) -> RetrainDecision:
        self._validate(context)
        ratio = context.eligible_new / context.eligible_total if context.eligible_total else 0.0

        if context.force_full:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "FORCED_FULL",
                "A full retrain was explicitly requested.",
            )
        if context.data_contract_changed:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "DATA_CONTRACT_CHANGED",
                "The model input contract changed, so the existing checkpoint is incompatible.",
            )
        if context.full_retrain_due:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "FULL_RETRAIN_DUE",
                "An externally configured full-retrain gate is due.",
            )
        # An explicit train request is checked twice.  Here, because a bootstrap
        # request arrives with no slice counts at all and must not be swallowed
        # by the counts gate below; and again after the ratio gate, because a
        # request carrying a small increment still has to produce an artifact
        # instead of falling through to REUSE.
        if context.explicit_train and context.eligible_new <= 0:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "EXPLICIT_TRAIN_REQUEST",
                "An explicit train-only request must produce a new model artifact.",
            )
        if not context.counts_available:
            return self._decision(
                context,
                ratio,
                RetrainMode.REUSE,
                "MODEL_SLICE_COUNTS_UNAVAILABLE",
                "No model/species/MHC/field-qualified increment count was supplied.",
            )
        if not context.usable_checkpoint:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "BOOTSTRAP_NO_CHECKPOINT",
                "No usable checkpoint exists for this model and data slice.",
            )
        if context.eligible_new <= 0:
            return self._decision(
                context,
                ratio,
                RetrainMode.REUSE,
                "NO_ELIGIBLE_INCREMENT",
                "No new records satisfy this model's data contract.",
            )
        if ratio >= context.full_ratio_threshold:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "LARGE_ACCUMULATED_DELTA",
                "The model-eligible increment exceeds the configured full-retrain ratio.",
            )
        if context.explicit_train:
            return self._decision(
                context,
                ratio,
                RetrainMode.FULL,
                "EXPLICIT_TRAIN_REQUEST",
                "An explicit train request retrains in full; there is no partial-update path.",
            )
        return self._decision(
            context,
            ratio,
            RetrainMode.REUSE,
            "ACCUMULATE_MORE_DATA",
            "The eligible increment is retained until it justifies a full retrain.",
        )

    def _validate(self, context: RetrainContext) -> None:
        if context.eligible_total < 0 or context.eligible_new < 0:
            raise ValueError("eligible record counts must be non-negative")
        if context.eligible_new > context.eligible_total:
            raise ValueError("eligible_new cannot exceed eligible_total")
        if not 0 <= context.full_ratio_threshold <= 1:
            raise ValueError("full_ratio_threshold must be between 0 and 1")

    def _decision(
        self,
        context: RetrainContext,
        ratio: float,
        mode: RetrainMode,
        reason_code: str,
        reason: str,
    ) -> RetrainDecision:
        return RetrainDecision(
            mode=mode,
            reason_code=reason_code,
            reason=reason,
            eligible_total=context.eligible_total,
            eligible_new=context.eligible_new,
            eligible_delta_ratio=round(ratio, 6),
        )
