"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║          🎉 KEDRO PIPELINE FOR SLM FINETUNING - SETUP COMPLETE! 🎉          ║
║                                                                              ║
║                      LoRA & QLoRA End-to-End System                         ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝


📦 PROJECT STRUCTURE
════════════════════════════════════════════════════════════════════════════════

SLM-Finetunning-for-Tools-calling/
│
├── 📂 src/slm_finetuning/          # Main pipeline package
│   ├── nodes/                       # Pipeline nodes (business logic)
│   │   ├── data_generation.py      # Data loading & splitting
│   │   ├── data_preparation.py     # Tokenization & formatting
│   │   ├── model_config.py         # Model & LoRA/QLoRA setup
│   │   ├── training.py             # Training with SFTTrainer
│   │   ├── inference.py            # Prediction generation
│   │   └── evaluation.py           # Metrics & evaluation
│   │
│   ├── pipelines/                  # Pipeline definitions
│   │   └── end_to_end.py           # Complete pipeline assembly
│   │
│   ├── pipeline_registry.py        # Pipeline registration
│   └── settings.py                 # Kedro settings
│
├── 📂 conf/base/                   # Configuration
│   ├── parameters.yml              # Main config (default)
│   ├── parameters_lora.yml         # LoRA preset
│   ├── parameters_qlora.yml        # QLoRA preset
│   └── catalog.yml                 # Data catalog
│
├── 📂 Data/                        # Input data
│   ├── function_spec.json          # Function specifications
│   └── training_data.csv           # Training dataset
│
├── 📂 models/                      # Model outputs
│   ├── checkpoint_dir/             # Training checkpoints
│   └── fine_tuned_adapter/         # Final LoRA adapters
│
├── 📂 evaluation/                  # Evaluation outputs
│   ├── predictions.csv             # Predictions with metrics
│   ├── predictions.jsonl           # JSONL format
│   ├── metrics.json                # Evaluation metrics
│   └── evaluation_report.md        # Human-readable report
│
├── 📄 quickstart.py                # Easy pipeline launcher
├── 📄 create_sample_data.py        # Sample data generator
│
└── 📚 Documentation
    ├── KEDRO_PIPELINE_README.md    # Complete documentation
    ├── QUICK_REFERENCE.md          # Command reference
    ├── USAGE_EXAMPLES.py           # Detailed examples
    └── SETUP_COMPLETE.md           # Setup guide


🎯 QUICK START
════════════════════════════════════════════════════════════════════════════════

1️⃣  Install Dependencies
   ┌────────────────────────────────────────────────────────────────┐
   │ uv sync                                                         │
   │ # or                                                            │
   │ pip install -e .                                                │
   └────────────────────────────────────────────────────────────────┘

2️⃣  Prepare Data
   ┌────────────────────────────────────────────────────────────────┐
   │ python create_sample_data.py                                    │
   │ # Creates sample data for testing                               │
   │                                                                  │
   │ # Or use your own data in Data/training_data.csv               │
   └────────────────────────────────────────────────────────────────┘

3️⃣  Configure (Edit conf/base/parameters.yml)
   ┌────────────────────────────────────────────────────────────────┐
   │ model_name: "Qwen/Qwen2.5-0.5B-Instruct"                       │
   │ use_quantization: false  # true for QLoRA                      │
   │ training_data_path: "Data/training_data.csv"                   │
   └────────────────────────────────────────────────────────────────┘

4️⃣  Run Pipeline
   ┌────────────────────────────────────────────────────────────────┐
   │ # Full pipeline with LoRA                                       │
   │ python quickstart.py --full                                     │
   │                                                                  │
   │ # Full pipeline with QLoRA (memory efficient)                   │
   │ python quickstart.py --full --qlora                            │
   │                                                                  │
   │ # Training only                                                 │
   │ python quickstart.py --training                                 │
   │                                                                  │
   │ # Inference only                                                │
   │ python quickstart.py --inference                                │
   └────────────────────────────────────────────────────────────────┘

5️⃣  Check Results
   ┌────────────────────────────────────────────────────────────────┐
   │ cat evaluation/evaluation_report.md                             │
   │ cat evaluation/metrics.json                                     │
   │ ls models/fine_tuned_adapter/                                   │
   └────────────────────────────────────────────────────────────────┘


🔄 PIPELINE FLOW
════════════════════════════════════════════════════════════════════════════════

    ┌─────────────────┐
    │  Load Function  │
    │  Specifications │
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │  Load Training  │
    │      Data       │
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │  Split Data     │
    │ Train/Val/Test  │
    └────────┬────────┘
             │
    ┌────────▼────────┐     ┌─────────────────┐
    │ Convert to HF   │     │ Load Tokenizer  │
    │   Datasets      │     │                 │
    └────────┬────────┘     └────────┬────────┘
             │                       │
             │              ┌────────▼────────┐
             │              │  Load Model +   │
             │              │  LoRA/QLoRA     │
             │              │  Configuration  │
             │              └────────┬────────┘
             │                       │
    ┌────────▼───────────────────────▼────────┐
    │      Apply Chat Template &              │
    │      Prepare for Training                │
    └────────┬────────────────────────────────┘
             │
    ┌────────▼────────┐
    │  Train Model    │
    │  with LoRA/     │
    │  QLoRA          │
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │   Save Model    │
    │   & Adapters    │
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │   Generate      │
    │   Predictions   │
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │   Evaluate      │
    │   Performance   │
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │  Create Report  │
    └─────────────────┘


⚙️  CONFIGURATION OPTIONS
════════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────┐
│ LORA (Full Precision)                                                   │
├─────────────────────────────────────────────────────────────────────────┤
│ use_quantization: false                                                 │
│ peft_config:                                                            │
│   r: 16                    # LoRA rank                                  │
│   lora_alpha: 32           # Scaling factor                             │
│   lora_dropout: 0.05       # Dropout                                    │
│                                                                          │
│ ✅ Better accuracy          ❌ More GPU memory                          │
│ ✅ Faster inference         ❌ Slower training                          │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ QLORA (4-bit Quantization)                                             │
├─────────────────────────────────────────────────────────────────────────┤
│ use_quantization: true                                                  │
│ quantization_config:                                                    │
│   load_in_4bit: true                                                    │
│   bnb_4bit_quant_type: "nf4"                                           │
│   bnb_4bit_compute_dtype: "bfloat16"                                   │
│                                                                          │
│ ✅ 4x less memory          ❌ Slightly lower accuracy                   │
│ ✅ Train larger models     ❌ Slightly slower inference                 │
└─────────────────────────────────────────────────────────────────────────┘


📊 GPU MEMORY GUIDE
════════════════════════════════════════════════════════════════════════════════

┌────────────┬──────────────┬─────────────┬───────────────┬──────────────┐
│ GPU Memory │ Method       │ Batch Size  │ Gradient Acc  │ Command      │
├────────────┼──────────────┼─────────────┼───────────────┼──────────────┤
│ 8 GB       │ QLoRA        │ 1           │ 16            │ --qlora      │
│ 16 GB      │ QLoRA        │ 4           │ 4             │ --qlora      │
│ 24 GB      │ LoRA         │ 8           │ 2             │ --full       │
│ 40 GB+     │ LoRA         │ 16          │ 1             │ --full       │
└────────────┴──────────────┴─────────────┴───────────────┴──────────────┘


🎓 COMMON COMMANDS
════════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────┐
│ Full Pipeline                                                           │
├─────────────────────────────────────────────────────────────────────────┤
│ kedro run                              # Default full pipeline          │
│ python quickstart.py --full            # Using quickstart               │
│ python quickstart.py --full --qlora    # With QLoRA                     │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ Training Only                                                           │
├─────────────────────────────────────────────────────────────────────────┤
│ kedro run --pipeline training          # Standard LoRA                  │
│ python quickstart.py --training        # Using quickstart               │
│ python quickstart.py --training --qlora # With QLoRA                    │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ Inference Only                                                          │
├─────────────────────────────────────────────────────────────────────────┤
│ kedro run --pipeline inference         # Standard                       │
│ python quickstart.py --inference       # Using quickstart               │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ Parameter Override                                                      │
├─────────────────────────────────────────────────────────────────────────┤
│ kedro run --params "training_config.num_train_epochs:3"                │
│ kedro run --params "use_quantization:true"                             │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ Visualization                                                           │
├─────────────────────────────────────────────────────────────────────────┤
│ pip install kedro-viz                  # Install                        │
│ kedro viz                              # Start server                   │
└─────────────────────────────────────────────────────────────────────────┘


📈 EXPECTED OUTPUTS
════════════════════════════════════════════════════════════════════════════════

After successful training:

📄 models/fine_tuned_adapter/
   ├── adapter_config.json           # LoRA configuration
   ├── adapter_model.safetensors     # LoRA weights
   └── tokenizer files...            # Tokenizer

📄 evaluation/predictions.csv
   Columns: prompt, response, prediction, metrics...

📄 evaluation/metrics.json
   {
     "function_accuracy": 0.92,
     "parameter_accuracy": 0.88,
     "exact_match_accuracy": 0.85,
     "avg_inference_time": 0.045,
     "avg_tokens_per_second": 156.3
   }

📄 evaluation/evaluation_report.md
   Human-readable evaluation summary


🔧 CUSTOMIZATION
════════════════════════════════════════════════════════════════════════════════

✨ Add Custom Nodes
   → Edit src/slm_finetuning/nodes/
   → Register in src/slm_finetuning/pipelines/end_to_end.py

✨ Change Model
   → Update model_name in conf/base/parameters.yml
   → Options: Qwen, Llama, Phi, Mistral, etc.

✨ Adjust Training
   → Edit training_config in parameters.yml
   → Modify epochs, learning rate, batch size, etc.

✨ Custom Data Processing
   → Modify data_preparation.py
   → Add preprocessing steps


🐛 TROUBLESHOOTING
════════════════════════════════════════════════════════════════════════════════

❌ CUDA Out of Memory
   ✅ python quickstart.py --training --qlora
   ✅ Reduce batch size in parameters.yml
   ✅ Increase gradient_accumulation_steps

❌ Slow Training
   ✅ Use smaller model (0.5B instead of 1.5B)
   ✅ Reduce max_seq_length
   ✅ Enable bf16 training

❌ Poor Performance
   ✅ Increase num_train_epochs
   ✅ Increase LoRA rank (r)
   ✅ Improve training data quality


📚 DOCUMENTATION
════════════════════════════════════════════════════════════════════════════════

📖 KEDRO_PIPELINE_README.md    → Complete pipeline documentation
📖 QUICK_REFERENCE.md           → Command cheat sheet
📖 USAGE_EXAMPLES.py            → Code examples and scenarios
📖 SETUP_COMPLETE.md            → Setup and deployment guide


✨ FEATURES
════════════════════════════════════════════════════════════════════════════════

✅ End-to-end automation          ✅ LoRA support
✅ QLoRA (4-bit quantization)     ✅ Memory optimization
✅ Gradient checkpointing          ✅ Mixed precision (bf16)
✅ Automatic evaluation            ✅ Comprehensive metrics
✅ Model checkpointing             ✅ Easy configuration
✅ Modular design                  ✅ Production ready
✅ Kedro integration               ✅ Reproducible


🚀 GET STARTED NOW
════════════════════════════════════════════════════════════════════════════════

   python quickstart.py --full --qlora


╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                     🎉 Happy Finetuning! 🎉                                 ║
║                                                                              ║
║              For questions, check the documentation files                   ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

if __name__ == "__main__":
    print(__doc__)
