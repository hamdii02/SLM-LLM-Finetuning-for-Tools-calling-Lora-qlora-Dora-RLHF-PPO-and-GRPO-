"""Project pipelines."""
from typing import Dict

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline

from slm_finetuning.pipelines.end_to_end import (
    create_full_pipeline,
    create_inference_only_pipeline,
    create_training_only_pipeline,
    create_rlhf_ppo_pipeline,
    create_grpo_pipeline,
)


def register_pipelines() -> Dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    full_pipeline = create_full_pipeline()
    training_pipeline = create_training_only_pipeline()
    inference_pipeline = create_inference_only_pipeline()
    rlhf_ppo_pipeline = create_rlhf_ppo_pipeline()
    grpo_pipeline = create_grpo_pipeline()

    return {
        "__default__": full_pipeline,
        "full": full_pipeline,
        "training": training_pipeline,
        "inference": inference_pipeline,
        "rlhf_ppo": rlhf_ppo_pipeline,
        "grpo": grpo_pipeline,
    }
