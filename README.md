# SLM Fine-Tuning for Function Calling

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![Transformers](https://img.shields.io/badge/🤗_Transformers-4.40+-yellow.svg)
![Kedro](https://img.shields.io/badge/Kedro-0.19+-ffc900.svg)
![PEFT](https://img.shields.io/badge/PEFT-LoRA/QLoRA/DoRA-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

A production-ready pipeline for fine-tuning Small Language Models (SLMs) using parameter-efficient methods: **LoRA**, **QLoRA**, and **DoRA**. Built with Kedro for reproducible ML workflows.

## ✨ Features

- 🎯 **Three Adapter Methods**: LoRA, QLoRA (4-bit), and DoRA (weight-decomposed)
- 🚀 **End-to-End Pipeline**: Data prep → Training → Inference → Evaluation
- 📊 **Comprehensive Metrics**: Function accuracy, parameter matching, error analysis
- 🔧 **Easy to Use**: Interactive scripts and one-command execution
- 💾 **Memory Efficient**: Support for training on consumer GPUs

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd SLM-Finetunning-for-Tools-calling

# Install dependencies
uv sync
# or
pip install -e .
```

### Run Training

**Option 1: Interactive Menu**
```bash
./RUN_PIPELINE.sh
```

**Option 2: Direct Command**
```bash
# Standard LoRA (16GB+ GPU)
python quickstart.py --full

# QLoRA - Memory efficient (4-8GB GPU)
python quickstart.py --full --qlora

# DoRA - Best accuracy (16GB+ GPU)
python quickstart.py --full --dora
```

**Option 3: Kedro**
```bash
kedro run --pipeline=training --env=lora   # or qlora, dora
```

## 📊 Adapter Comparison

| Method | Memory | Speed | Accuracy | Best For |
|--------|--------|-------|----------|----------|
| **LoRA** | High | Fast | Good | Standard training |
| **QLoRA** | Low | Slower | Good | Limited GPU memory |
| **DoRA** | High | Medium | Better | Maximum accuracy |

[📖 Detailed Comparison](docs/adapter-comparison.md)

## 📁 Project Structure

```
├── conf/              # Configurations (lora, qlora, dora)
├── Data/              # Training data and function specs
├── models/            # Fine-tuned adapters
├── evaluation/        # Metrics and predictions
└── src/slm_finetuning/
    ├── nodes/         # Pipeline nodes
    └── pipelines/     # Kedro pipelines
```

## 🔧 Requirements

- Python 3.10+
- CUDA-capable GPU (4GB+ for QLoRA, 16GB+ for LoRA/DoRA)
- 20GB disk space

## 📚 Documentation

- [Adapter Methods Comparison](docs/adapter-comparison.md)
- [Pipeline Overview](PIPELINE_OVERVIEW.py)
- [Evaluation Report](evaluation/evaluation_report.md)

## 🤝 Contributing

Built with Kedro for reproducible, production-ready ML pipelines.
