#!/bin/bash

echo "╔══════════════════════════════════════════════════════════════════════════════╗"
echo "║                                                                              ║"
echo "║          🚀 SLM Finetuning Pipeline - Quick Start Script 🚀                 ║"
echo "║                                                                              ║"
echo "╚══════════════════════════════════════════════════════════════════════════════╝"
echo ""

# Check if uv is available
if command -v uv &> /dev/null; then
    PYTHON_CMD="uv run python"
else
    PYTHON_CMD="python3"
fi

echo "📦 Using Python command: $PYTHON_CMD"
echo ""

# Function to show menu
show_menu() {
    echo "Please choose an option:"
    echo ""
    echo "  1) 🔄 Run FULL pipeline (preprocess → train → evaluate)"
    echo "  2) 💾 Run FULL pipeline with QLoRA (memory efficient)"
    echo "  3) � Run FULL pipeline with DoRA (better accuracy)"
    echo "  4) 🏋️  Run TRAINING only"
    echo "  5) 🏋️  Run TRAINING with QLoRA"
    echo "  6) 🏋️  Run TRAINING with DoRA"
    echo "  7) 🔮 Run INFERENCE only (requires trained model)"
    echo "  8) 📊 Run EVALUATION only"
    echo "  9) 🎨 Visualize pipeline (kedro viz)"
    echo "  10) ℹ️  Show pipeline info"
    echo "  11) 🚪 Exit"
    echo ""
}

# Main loop
while true; do
    show_menu
    read -p "Enter your choice [1-11]: " choice
    echo ""

    case $choice in
        1)
            echo "🚀 Running FULL pipeline with standard LoRA..."
            $PYTHON_CMD quickstart.py --full
            ;;
        2)
            echo "🚀 Running FULL pipeline with QLoRA (4-bit quantization)..."
            $PYTHON_CMD quickstart.py --full --qlora
            ;;
        3)
            echo "🚀 Running FULL pipeline with DoRA (Weight-Decomposed LoRA)..."
            $PYTHON_CMD quickstart.py --full --dora
            ;;
        4)
            echo "🏋️  Running TRAINING pipeline..."
            $PYTHON_CMD quickstart.py --training
            ;;
        5)
            echo "🏋️  Running TRAINING with QLoRA..."
            $PYTHON_CMD quickstart.py --training --qlora
            ;;
        6)
            echo "🏋️  Running TRAINING with DoRA..."
            $PYTHON_CMD quickstart.py --training --dora
            ;;
        7)
            echo "🔮 Running INFERENCE pipeline..."
            $PYTHON_CMD quickstart.py --inference
            ;;
        8)
            echo "📊 Running EVALUATION..."
            kedro run --tags evaluation
            ;;
        9)
            echo "🎨 Starting Kedro Viz..."
            pip install kedro-viz 2>/dev/null
            kedro viz
            ;;
        10)
            echo "ℹ️  Pipeline Information:"
            echo ""
            kedro catalog list 2>/dev/null || echo "Run 'pip install kedro' first"
            echo ""
            echo "Available pipelines:"
            echo "  - full: Complete end-to-end pipeline"
            echo "  - training: Data prep + model training"
            echo "  - inference: Predictions + evaluation"
            echo ""
            echo "Available configurations:"
            echo "  - lora: Standard LoRA (--env=lora)"
            echo "  - qlora: QLoRA with 4-bit quantization (--env=qlora)"
            echo "  - dora: DoRA - Weight-Decomposed LoRA (--env=dora)"
            ;;
        11)
            echo "👋 Goodbye!"
            exit 0
            ;;
        *)
            echo "❌ Invalid choice. Please try again."
            ;;
    esac

    echo ""
    echo "Press Enter to continue..."
    read
    clear
done
