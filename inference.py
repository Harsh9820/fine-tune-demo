# inference.py

# Import the tokenizer factory from Hugging Face Transformers
from transformers import AutoTokenizer
# Import the causal LM model loader
from transformers import AutoModelForCausalLM

# Path candidates for the saved model or adapter directory (training saves to `fine_tune_demo`)
import os
model_path = "fine_tune_demo"

# Helpful local-check: avoid trying to download `model_path` from Hugging Face
if not os.path.isdir(model_path):
    raise OSError(
        f"Local model folder '{model_path}' not found.\n"
        "Run the training script to create it, or set `model_path` to an existing folder.\n"
        "If you intended to load a Hugging Face repo, ensure the name is valid and you are authenticated (hf auth login)."
    )

# Load the tokenizer from the saved path
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Load the model from the saved path (if this is a merged model)
model = AutoModelForCausalLM.from_pretrained(model_path)

"""
    NOTE: If you trained with PEFT/LoRA, prefer loading via PeftModel:
    base = AutoModelForCausalLM.from_pretrained(base_model_name)
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, "fine_tune_demo")
    This ensures adapter weights are applied to the base model.
"""

# Define a short prompt to test the model
prompt = """
    --- Question:
    What is spring?

    --- Answer:
"""

# Tokenize the prompt and return PyTorch tensors
inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

# Generate text from the model using the tokenized inputs
outputs = model.generate(
    **inputs,
    max_new_tokens=100
)

# Decode the first output sequence back to readable text
print(
    tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
)