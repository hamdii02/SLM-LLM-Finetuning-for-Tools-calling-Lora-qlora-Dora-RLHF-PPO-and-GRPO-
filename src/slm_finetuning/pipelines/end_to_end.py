"""Complete end-to-end pipeline for SLM finetuning with LoRA/QLoRA."""

from kedro.pipeline import Pipeline, node

from slm_finetuning.nodes.data_generation import (
    convert_to_hf_dataset,
    load_existing_data,
    load_function_specs,
    split_data,
)
from slm_finetuning.nodes.data_preparation import (
    load_tokenizer,
    prepare_datasets_for_training,
)
from slm_finetuning.nodes.evaluation import (
    create_evaluation_report,
    evaluate_predictions,
    load_function_specs_for_eval,
    save_evaluation_metrics,
)
from slm_finetuning.nodes.inference import generate_predictions, save_predictions
from slm_finetuning.nodes.model_config import setup_model_and_config
from slm_finetuning.nodes.training import run_training_pipeline
from slm_finetuning.nodes.rlhf_training import (
    run_rlhf_ppo_pipeline,
    run_grpo_pipeline,
)


def create_full_pipeline(**kwargs) -> Pipeline:
    """
    Create complete end-to-end pipeline.
    
    This includes:
    1. Data preparation
    2. Model preparation (with LoRA/QLoRA)
    3. Training
    4. Inference
    5. Evaluation
    
    Returns:
        Complete pipeline
    """
    return Pipeline(
        [
            # ===== Data Preparation =====
            node(
                func=load_function_specs,
                inputs="params:data_preparation.function_spec_path",
                outputs="function_specs",
                name="load_function_specs",
                tags=["data_prep"],
            ),
            node(
                func=load_existing_data,
                inputs="params:data_preparation.training_data_path",
                outputs="raw_data",
                name="load_training_data",
                tags=["data_prep"],
            ),
            node(
                func=split_data,
                inputs=[
                    "raw_data",
                    "params:data_preparation.data_split.train_ratio",
                    "params:data_preparation.data_split.val_ratio",
                    "params:data_preparation.data_split.test_ratio",
                    "params:data_preparation.data_split.seed",
                ],
                outputs="data_splits",
                name="split_data",
                tags=["data_prep"],
            ),
            node(
                func=convert_to_hf_dataset,
                inputs="data_splits",
                outputs="hf_datasets",
                name="convert_to_hf_dataset",
                tags=["data_prep"],
            ),
            # ===== Model & Tokenizer Preparation =====
            node(
                func=load_tokenizer,
                inputs="params:model_preparation.model_name",
                outputs="tokenizer",
                name="load_tokenizer",
                tags=["model_prep"],
            ),
            node(
                func=prepare_datasets_for_training,
                inputs=[
                    "hf_datasets",
                    "tokenizer",
                    "params:model_preparation.system_prompt",
                    "params:model_preparation.max_seq_length",
                    "params:model_preparation.prompt_column",
                    "params:model_preparation.response_column",
                ],
                outputs="prepared_datasets",
                name="prepare_datasets",
                tags=["model_prep"],
            ),
            node(
                func=setup_model_and_config,
                inputs=[
                    "params:model_preparation.model_name",
                    "params:model_preparation.use_quantization",
                    "params:model_preparation.quantization_config",
                    "params:model_preparation.model_kwargs",
                    "params:model_preparation.peft_config",
                ],
                outputs="model_dict",
                name="setup_model",
                tags=["model_prep"],
            ),
            # ===== Training =====
            node(
                func=run_training_pipeline,
                inputs=[
                    "model_dict",
                    "tokenizer",
                    "prepared_datasets",
                    "params:training.training_config",
                    "params:training.data_collator_config",
                    "params:training.final_model_dir",
                ],
                outputs="training_results",
                name="train_model",
                tags=["training"],
            ),
            # ===== Inference =====
            node(
                func=generate_predictions,
                inputs=[
                    "params:training.final_model_dir",
                    "data_splits",
                    "params:model_preparation.system_prompt",
                    "params:model_preparation.model_name",
                    "params:model_preparation.prompt_column",
                    "params:inference.max_new_tokens",
                ],
                outputs="predictions_df",
                name="generate_predictions",
                tags=["inference"],
            ),
            node(
                func=save_predictions,
                inputs=[
                    "predictions_df",
                    "params:inference.predictions_output_path",
                    "params:inference.predictions_jsonl_path",
                ],
                outputs="predictions_path",
                name="save_predictions",
                tags=["inference"],
            ),
            # ===== Evaluation =====
            node(
                func=load_function_specs_for_eval,
                inputs="params:data_preparation.function_spec_path",
                outputs="function_specs_eval",
                name="load_function_specs_eval",
                tags=["evaluation"],
            ),
            node(
                func=evaluate_predictions,
                inputs=[
                    "predictions_df",
                    "function_specs_eval",
                    "params:model_preparation.response_column",
                    "params:evaluation.prediction_column",
                    "params:evaluation.ground_truth_function_column",
                ],
                outputs="evaluation_metrics",
                name="evaluate_predictions",
                tags=["evaluation"],
            ),
            node(
                func=save_evaluation_metrics,
                inputs=[
                    "evaluation_metrics",
                    "params:evaluation.metrics_output_path",
                ],
                outputs="metrics_path",
                name="save_metrics",
                tags=["evaluation"],
            ),
            node(
                func=create_evaluation_report,
                inputs=[
                    "evaluation_metrics",
                    "predictions_df",
                    "params:evaluation.report_output_dir",
                ],
                outputs="report_path",
                name="create_report",
                tags=["evaluation"],
            ),
        ]
    )


def create_training_only_pipeline(**kwargs) -> Pipeline:
    """
    Create pipeline for training only (no inference/evaluation).
    
    Returns:
        Training-only pipeline
    """
    return Pipeline(
        [
            # Data Preparation nodes
            node(
                func=load_function_specs,
                inputs="params:data_preparation.function_spec_path",
                outputs="function_specs",
                name="load_function_specs",
                tags=["data_prep"],
            ),
            node(
                func=load_existing_data,
                inputs="params:data_preparation.training_data_path",
                outputs="raw_data",
                name="load_training_data",
                tags=["data_prep"],
            ),
            node(
                func=split_data,
                inputs=[
                    "raw_data",
                    "params:data_preparation.data_split.train_ratio",
                    "params:data_preparation.data_split.val_ratio",
                    "params:data_preparation.data_split.test_ratio",
                    "params:data_preparation.data_split.seed",
                ],
                outputs="data_splits",
                name="split_data",
                tags=["data_prep"],
            ),
            node(
                func=convert_to_hf_dataset,
                inputs="data_splits",
                outputs="hf_datasets",
                name="convert_to_hf_dataset",
                tags=["data_prep"],
            ),
            # Model Preparation nodes
            node(
                func=load_tokenizer,
                inputs="params:model_preparation.model_name",
                outputs="tokenizer",
                name="load_tokenizer",
                tags=["model_prep"],
            ),
            node(
                func=prepare_datasets_for_training,
                inputs=[
                    "hf_datasets",
                    "tokenizer",
                    "params:model_preparation.system_prompt",
                    "params:model_preparation.max_seq_length",
                    "params:model_preparation.prompt_column",
                    "params:model_preparation.response_column",
                ],
                outputs="prepared_datasets",
                name="prepare_datasets",
                tags=["model_prep"],
            ),
            node(
                func=setup_model_and_config,
                inputs=[
                    "params:model_preparation.model_name",
                    "params:model_preparation.use_quantization",
                    "params:model_preparation.quantization_config",
                    "params:model_preparation.model_kwargs",
                    "params:model_preparation.peft_config",
                ],
                outputs="model_dict",
                name="setup_model",
                tags=["model_prep"],
            ),
            # Training nodes
            node(
                func=run_training_pipeline,
                inputs=[
                    "model_dict",
                    "tokenizer",
                    "prepared_datasets",
                    "params:training.training_config",
                    "params:training.data_collator_config",
                    "params:training.final_model_dir",
                ],
                outputs="training_results",
                name="train_model",
                tags=["training"],
            ),
        ]
    )


def create_inference_only_pipeline(**kwargs) -> Pipeline:
    """
    Create pipeline for inference only (assumes trained model exists).
    Requires data_splits to be available in the catalog.
    
    Returns:
        Inference-only pipeline
    """
    return Pipeline(
        [
            # Inference nodes
            node(
                func=generate_predictions,
                inputs=[
                    "params:training.final_model_dir",
                    "data_splits",  # Must be loaded separately
                    "params:model_preparation.system_prompt",
                    "params:model_preparation.model_name",
                    "params:model_preparation.prompt_column",
                    "params:inference.max_new_tokens",
                ],
                outputs="predictions_df",
                name="generate_predictions",
                tags=["inference"],
            ),
            node(
                func=save_predictions,
                inputs=[
                    "predictions_df",
                    "params:inference.predictions_output_path",
                    "params:inference.predictions_jsonl_path",
                ],
                outputs="predictions_path",
                name="save_predictions",
                tags=["inference"],
            ),
            # Evaluation nodes
            node(
                func=load_function_specs_for_eval,
                inputs="params:data_preparation.function_spec_path",
                outputs="function_specs_eval",
                name="load_function_specs_eval",
                tags=["evaluation"],
            ),
            node(
                func=evaluate_predictions,
                inputs=[
                    "predictions_df",
                    "function_specs_eval",
                    "params:model_preparation.response_column",
                    "params:evaluation.prediction_column",
                    "params:evaluation.ground_truth_function_column",
                ],
                outputs="evaluation_metrics",
                name="evaluate_predictions",
                tags=["evaluation"],
            ),
            node(
                func=save_evaluation_metrics,
                inputs=[
                    "evaluation_metrics",
                    "params:evaluation.metrics_output_path",
                ],
                outputs="metrics_path",
                name="save_metrics",
                tags=["evaluation"],
            ),
            node(
                func=create_evaluation_report,
                inputs=[
                    "evaluation_metrics",
                    "predictions_df",
                    "params:evaluation.report_output_dir",
                ],
                outputs="report_path",
                name="create_report",
                tags=["evaluation"],
            ),
        ]
    )


def create_rlhf_ppo_pipeline(**kwargs) -> Pipeline:
    """
    Create pipeline for RLHF training using PPO.
    
    Returns:
        RLHF PPO pipeline
    """
    return Pipeline(
        [
            # Data Preparation nodes
            node(
                func=load_function_specs,
                inputs="params:data_preparation.function_spec_path",
                outputs="function_specs",
                name="load_function_specs",
                tags=["data_prep"],
            ),
            node(
                func=load_existing_data,
                inputs="params:data_preparation.training_data_path",
                outputs="raw_data",
                name="load_training_data",
                tags=["data_prep"],
            ),
            node(
                func=split_data,
                inputs=[
                    "raw_data",
                    "params:data_preparation.data_split.train_ratio",
                    "params:data_preparation.data_split.val_ratio",
                    "params:data_preparation.data_split.test_ratio",
                    "params:data_preparation.data_split.seed",
                ],
                outputs="data_splits",
                name="split_data",
                tags=["data_prep"],
            ),
            node(
                func=convert_to_hf_dataset,
                inputs="data_splits",
                outputs="hf_datasets",
                name="convert_to_hf_dataset",
                tags=["data_prep"],
            ),
            # Model Preparation
            node(
                func=load_tokenizer,
                inputs="params:model_preparation.model_name",
                outputs="tokenizer",
                name="load_tokenizer",
                tags=["model_prep"],
            ),
            node(
                func=prepare_datasets_for_training,
                inputs=[
                    "hf_datasets",
                    "tokenizer",
                    "params:model_preparation.system_prompt",
                    "params:model_preparation.max_seq_length",
                    "params:model_preparation.prompt_column",
                    "params:model_preparation.response_column",
                ],
                outputs="prepared_datasets",
                name="prepare_datasets",
                tags=["model_prep"],
            ),
            node(
                func=setup_model_and_config,
                inputs=[
                    "params:model_preparation.model_name",
                    "params:model_preparation.use_quantization",
                    "params:model_preparation.quantization_config",
                    "params:model_preparation.model_kwargs",
                    "params:model_preparation.peft_config",
                ],
                outputs="model_dict",
                name="setup_model",
                tags=["model_prep"],
            ),
            # RLHF PPO Training
            node(
                func=run_rlhf_ppo_pipeline,
                inputs=[
                    "model_dict",
                    "tokenizer",
                    "prepared_datasets",
                    "params:ppo_training.ppo_config",
                    "params:ppo_training.reward_config",
                    "params:ppo_training.ppo_config.output_dir",
                    "params:use_sft_model",
                    "params:sft_model_path",
                    "params:model_preparation.model_name",
                    "params:model_preparation.model_kwargs",
                    "params:model_preparation.use_quantization",
                    "params:model_preparation.quantization_config",
                ],
                outputs="rlhf_ppo_results",
                name="train_with_ppo",
                tags=["rlhf", "ppo"],
            ),
        ]
    )


def create_grpo_pipeline(**kwargs) -> Pipeline:
    """
    Create pipeline for GRPO training.
    
    Returns:
        GRPO pipeline
    """
    return Pipeline(
        [
            # Data Preparation nodes
            node(
                func=load_function_specs,
                inputs="params:data_preparation.function_spec_path",
                outputs="function_specs",
                name="load_function_specs",
                tags=["data_prep"],
            ),
            node(
                func=load_existing_data,
                inputs="params:data_preparation.training_data_path",
                outputs="raw_data",
                name="load_training_data",
                tags=["data_prep"],
            ),
            node(
                func=split_data,
                inputs=[
                    "raw_data",
                    "params:data_preparation.data_split.train_ratio",
                    "params:data_preparation.data_split.val_ratio",
                    "params:data_preparation.data_split.test_ratio",
                    "params:data_preparation.data_split.seed",
                ],
                outputs="data_splits",
                name="split_data",
                tags=["data_prep"],
            ),
            node(
                func=convert_to_hf_dataset,
                inputs="data_splits",
                outputs="hf_datasets",
                name="convert_to_hf_dataset",
                tags=["data_prep"],
            ),
            # Model Preparation
            node(
                func=load_tokenizer,
                inputs="params:model_preparation.model_name",
                outputs="tokenizer",
                name="load_tokenizer",
                tags=["model_prep"],
            ),
            node(
                func=prepare_datasets_for_training,
                inputs=[
                    "hf_datasets",
                    "tokenizer",
                    "params:model_preparation.system_prompt",
                    "params:model_preparation.max_seq_length",
                    "params:model_preparation.prompt_column",
                    "params:model_preparation.response_column",
                ],
                outputs="prepared_datasets",
                name="prepare_datasets",
                tags=["model_prep"],
            ),
            node(
                func=setup_model_and_config,
                inputs=[
                    "params:model_preparation.model_name",
                    "params:model_preparation.use_quantization",
                    "params:model_preparation.quantization_config",
                    "params:model_preparation.model_kwargs",
                    "params:model_preparation.peft_config",
                ],
                outputs="model_dict",
                name="setup_model",
                tags=["model_prep"],
            ),
            # GRPO Training
            node(
                func=run_grpo_pipeline,
                inputs=[
                    "model_dict",
                    "tokenizer",
                    "prepared_datasets",
                    "params:grpo_training.grpo_config",
                    "params:grpo_training.reward_config",
                    "params:grpo_training.grpo_config.output_dir",
                    "params:use_sft_model",
                    "params:sft_model_path",
                    "params:model_preparation.model_name",
                    "params:model_preparation.model_kwargs",
                    "params:model_preparation.use_quantization",
                    "params:model_preparation.quantization_config",
                ],
                outputs="grpo_results",
                name="train_with_grpo",
                tags=["grpo"],
            ),
        ]
    )
