# Import tokenizer class for preprocessing text
from transformers import AutoTokenizer
# Import causal LM model class for training
from transformers import AutoModelForCausalLM
# Import LoRA config builder from PEFT library
from peft import LoraConfig
# Utility to wrap a base model with LoRA adapters
from peft import get_peft_model
# Dataset loader for JSON/JSONL files
from datasets import load_dataset
# Training configuration container
from transformers import TrainingArguments
# High-level Trainer API for training loop
from transformers import Trainer

# Load the training data from a JSONL file into a DatasetDict
dataset = load_dataset(
    "json",
    data_files="data/train.jsonl"
)

# The base pretrained model identifier to fine-tune
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Instantiate the tokenizer from the base model
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load the base causal LM model weights
model = AutoModelForCausalLM.from_pretrained(
    model_name
)

# Quick confirmation that model and tokenizer loaded
print("Model loaded successfully")

# Combine instruction and response into the single `text` field expected by tokenizer
def format_example(example):
    return {
        "text":
        f"""### Question:
{example['instruction']}

### Answer:
{example['response']}"""
    }

# Select the train split from the loaded dataset dict and map `format_example`
train_dataset = dataset["train"] if hasattr(dataset, "keys") and "train" in dataset else dataset
train_dataset = train_dataset.map(
    format_example
)
# print(train_dataset[0]["text"])

# Configure LoRA adapter hyperparameters
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Wrap the model with PEFT/LoRA adapters so only adapter parameters train
model = get_peft_model(
    model,
    lora_config
)

# (Optional) show which parameters are trainable after applying PEFT
# model.print_trainable_parameters()

# Tokenize a single example's combined `text` field and create labels
# so the causal LM can compute loss during training.
def tokenize_function(example):
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

"""
    At this point `dataset` is the raw output from `load_dataset("json", ...)`.
    Typical structure is a `DatasetDict` with a split key like 'train' and each
    example containing the original fields from your JSONL (e.g. 'instruction',
    'response'). The `tokenize_function` expects a key named 'text' which we
    build in `format_example()` above. We now preserve the train split in
    `train_dataset` and map transformation/tokenization on that split.

    Fixes / suggestions:
    - Use `train_dataset = dataset['train']` first, then `train_dataset = train_dataset.map(format_example)`.
    - Tokenize with `tokenized_dataset = train_dataset.map(tokenize_function)`.
    - If you prefer not to combine fields, change `tokenize_function` to use `instruction` and `response` directly.
"""

# Apply tokenization across the train split dataset
# If `load_dataset` produced a DatasetDict, we use `train_dataset`; otherwise
# we work directly on the single Dataset.
tokenized_dataset = train_dataset.map(tokenize_function)

# Training arguments: where to save, epochs, batch size, logging, and saving
training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    logging_steps=1,
    save_strategy="epoch",
    dataloader_pin_memory=False
)

# Create the Trainer. Ensure `train_dataset` is a single split Dataset.
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# Notes:
# - If `tokenized_dataset` is a DatasetDict, pass the `'train'` split to Trainer.
# - Saving PEFT adapters and loading them at inference requires using PeftModel
#   or saving a merged model depending on your workflow.

# Run the training loop (this will train only the adapter parameters)
trainer.train()

# Save the trained PEFT adapter (and optionally merged model) plus tokenizer
model.save_pretrained("fine_tune_demo")
tokenizer.save_pretrained("fine_tune_demo")