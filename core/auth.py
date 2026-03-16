"""
Authentication and environment setup utilities.
"""

import os
from pathlib import Path


def setup_environment(env_file: str = '.env'):
    """Load environment variables from .env file and authenticate with HuggingFace."""
    # Load environment variables
    env_path = Path(env_file)
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value.strip('"').strip("'")
        print(f"✓ Environment variables loaded from {env_file}")
    else:
        print(f"Warning: {env_file} not found")

    # Authenticate with HuggingFace
    if 'HUGGINGFACE_HUB_TOKEN' in os.environ:
        try:
            from huggingface_hub import login
            login(token=os.environ['HUGGINGFACE_HUB_TOKEN'])
            print("✓ Authenticated with HuggingFace")
            return True
        except Exception as e:
            print(f"Warning: Authentication failed: {e}")
            return False
    else:
        print("Warning: HUGGINGFACE_HUB_TOKEN not found in environment")
        return False