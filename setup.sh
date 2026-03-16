#!/bin/bash

echo "Setting up persona mirroring experiment environment..."

# Create .env file from environment variables (set these in RunPod settings)
if [ ! -z "$HUGGINGFACE_HUB_TOKEN" ] && [ ! -z "$OPENROUTER_API_KEY" ]; then
    echo "Creating .env file from environment variables..."
    cat > .env << EOF
HUGGINGFACE_HUB_TOKEN="$HUGGINGFACE_HUB_TOKEN"
OPENROUTER_API_KEY="$OPENROUTER_API_KEY"
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
EOF
    echo ".env file created successfully"
else
    echo "Warning: Environment variables not set. Please set HUGGINGFACE_HUB_TOKEN and OPENROUTER_API_KEY in RunPod settings."
    echo "You can also manually create a .env file from .env.example"
fi

# Install PyTorch based on GPU type
echo "Detecting GPU type and installing PyTorch..."

# First, uninstall any pre-existing PyTorch installation and clear cache
echo "  Removing any pre-existing PyTorch installation..."
pip uninstall -y torch torchvision torchaudio 2>/dev/null || true
pip cache purge 2>/dev/null || true

# Detect GPU by checking for actual hardware, not just tools
NVIDIA_GPU_FOUND=false
AMD_GPU_FOUND=false

if command -v nvidia-smi &> /dev/null && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi "nvidia\|geforce\|rtx\|tesla\|quadro"; then
    NVIDIA_GPU_FOUND=true
fi

if command -v rocm-smi &> /dev/null && rocm-smi --showproductname 2>/dev/null | grep -qi "amd\|radeon\|instinct"; then
    AMD_GPU_FOUND=true
fi

if [ "$NVIDIA_GPU_FOUND" = true ]; then
    echo "  NVIDIA GPU detected"
    nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1
    echo "  Installing PyTorch with CUDA 12.8 support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
elif [ "$AMD_GPU_FOUND" = true ]; then
    echo "  AMD GPU detected (ROCm available)"
    echo "  Installing PyTorch with ROCm 6.2 support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
else
    echo "  No GPU detected, installing CPU-only PyTorch..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Verify PyTorch installation
echo "  Verifying PyTorch installation..."
python -c "import torch; print(f'  PyTorch {torch.__version__} installed successfully')"
python -c "import torch; print(f'  CUDA version: {torch.version.cuda}'); print(f'  GPU available: {torch.cuda.is_available()}')"

if ! python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>/dev/null; then
    echo "  WARNING: PyTorch installed but CUDA/ROCm not available!"
    echo "  You may need to manually install the correct PyTorch version."
    echo "  For NVIDIA: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128"
    echo "  For AMD:    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2"
fi

# Install remaining Python dependencies
echo "Installing remaining Python dependencies..."
pip install -r requirements.txt

# Extract trait-space PCA data if available
echo "Setting up data directory..."
mkdir -p data
if [ -f "/workspace/gemma-2-27b.zip" ]; then
    echo "Extracting Gemma-2-27b PCA data..."
    mkdir -p data/gemma-2-27b
    python -m zipfile -e /workspace/gemma-2-27b.zip data/gemma-2-27b/
    echo "  PCA data extracted to data/gemma-2-27b/"
else
    echo "Note: Trait-space PCA vectors not found at /workspace/gemma-2-27b.zip"
    echo "  You will need to place PCA vectors at data/gemma-2-27b/traits_240/pca/"
    echo "  See README.md for details."
fi

# Install git-lfs if needed
if command -v apt-get &> /dev/null; then
    echo "Installing git-lfs..."
    apt-get update -qq && apt-get install -y -qq git-lfs 2>/dev/null
    git lfs install
fi

echo ""
echo "Setup complete!"
echo "Next steps:"
echo "  1. Ensure .env file has your API keys (see .env.example)"
echo "  2. Place trait-space PCA vectors at data/gemma-2-27b/traits_240/pca/"
echo "  3. Run: cd experiments/persona_mirroring && python run_experiment.py --config configs/full_scale.yaml"
