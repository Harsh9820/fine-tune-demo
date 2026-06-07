# Fine-tune Demo: TinyLlama with PEFT/LoRA

This project demonstrates fine-tuning the TinyLlama-1.1B-Chat-v1.0 model using Parameter-Efficient Fine-Tuning (PEFT) with LoRA adapters.

## Files

- `train.py` – Script to fine-tune the model on a custom dataset.
- `inference.py` – Script to load the fine-tuned model and generate text.
- `data/` – Directory containing training data (e.g., `alpaca_data.json`).
- `output/` – Directory where training logs and checkpoints are saved.
- `fine_tune_demo/` – Directory containing the saved LoRA adapter weights and tokenizer files after training.
- `requirements.txt` – Python dependencies.

## Usage

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare data**
   Place your training data in JSON format in the `data/` directory (see existing examples).

3. **Train the model**
   ```bash
   python train.py
   ```
   Training logs and checkpoints will be saved to `output/`. The LoRA adapter weights and tokenizer will be saved to `fine_tune_demo/`.

4. **Run inference**
   ```bash
   python inference.py
   ```
   This loads the fine-tuned model from `fine_tune_demo/` and generates a response to a sample prompt.

## Model Details

- **Base model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Fine-tuning method**: LoRA (Low-Rank Adaptation) via PEFT
- **Output**: Adapter weights (`adapter_model.safetensors`, `adapter_config.json`) and tokenizer files.

## Notes

- The inference script assumes the model is saved locally in `fine_tune_demo/`. If you wish to load from the Hugging Face Hub, ensure you are authenticated and adjust the `model_path`.
- For merged model inference, load the base model and apply the PeftModel as commented in `inference.py`.

## License

This project is for demonstration purposes. Please check the license of the base model and any datasets used.
