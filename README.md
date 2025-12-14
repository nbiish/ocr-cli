# OCR CLI

<div align="center">
  <hr width="50%">
  
  <h3>Support This Project</h3>
  <div style="display: flex; justify-content: center; gap: 20px; margin: 20px 0;">
    <div>
      <h4>Stripe</h4>
      <img src="qr-stripe-donation.png" alt="Scan to donate" width="180"/>
      <p><a href="https://raw.githubusercontent.com/nbiish/license-for-all-works/8e9b73b269add9161dc04bbdd79f818c40fca14e/qr-stripe-donation.png">Donate via Stripe</a></p>
    </div>
    <div style="display: flex; align-items: center;">
      <a href="https://www.buymeacoffee.com/nbiish"><img src="https://img.buymeacoffee.com/button-api/?text=Buy me a coffee&emoji=&slug=nbiish&button_colour=FFDD00&font_colour=000000&font_family=Cookie&outline_colour=000000&coffee_colour=ffffff" /></a>
    </div>
  </div>
  
  <hr width="50%">
</div>

A simple UV-installable CLI tool for document OCR using [Tencent HunyuanOCR](https://huggingface.co/tencent/HunyuanOCR) vision-language model.

## Features

- **1B Parameter Model**: Lightweight yet powerful OCR using HunyuanOCR
- **Multiple Tasks**: Text detection, extraction, parsing, and translation
- **Batch Processing**: Process single files or entire directories
- **Multiple Formats**: Output as plain text or JSON
- **GPU Acceleration**: Supports CUDA, MPS (Apple Silicon), and CPU

## Installation

```bash
# Using uv (recommended)
uv pip install .

# Or install from source with development dependencies
uv pip install -e ".[dev]"

# For vLLM backend support (higher performance)
uv pip install -e ".[vllm]"
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- ~4GB VRAM for GPU inference (bfloat16)

## Usage

### Basic OCR

```bash
# Process a single image
ocr-cli process image.png

# Process multiple images
ocr-cli process image1.png image2.jpg image3.webp

# Process all images in a directory
ocr-cli process ./documents/

# Recursive directory processing
ocr-cli process ./documents/ --recursive
```

### Task Types

```bash
# Default: detect text with coordinates
ocr-cli process image.png --task detect

# Extract plain text
ocr-cli process image.png --task extract

# Parse document structure
ocr-cli process image.png --task parse

# Translate text to English
ocr-cli process image.png --task translate

# List all available tasks
ocr-cli tasks
```

### Output Options

```bash
# Output to file
ocr-cli process image.png --output result.txt

# JSON format
ocr-cli process image.png --format json --output result.json

# Custom prompt
ocr-cli process image.png --prompt "Extract all numbers from this receipt"
```

### Advanced Options

```bash
# Use a local model
ocr-cli process image.png --model /path/to/local/model

# Adjust max tokens
ocr-cli process image.png --max-tokens 8192
```

### System Information

```bash
# Show version
ocr-cli --version

# Show system and model info
ocr-cli info
```

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- GIF (.gif)
- BMP (.bmp)
- WebP (.webp)
- TIFF (.tiff, .tif)

## Python API

```python
from ocr_cli.core import HunyuanOCR

# Initialize model
ocr = HunyuanOCR()

# Process single image
text = ocr.process_image("document.png", task="extract")
print(text)

# Process with custom prompt
text = ocr.process_image("receipt.jpg", prompt="Extract the total amount")

# Batch processing
results = ocr.process_batch(["doc1.png", "doc2.png"])
for path, text in results:
    print(f"{path}: {text[:100]}...")
```

## Model Information

**HunyuanOCR** is Tencent's end-to-end OCR expert Vision-Language Model:

- **Parameters**: 1 billion
- **Architecture**: Native multimodal (HunyuanVL)
- **Capabilities**: Text spotting, document parsing, information extraction, VQA, translation
- **Languages**: Multilingual support including Chinese, English, and more

## Project Structure

```
ocr-cli/
├── .gitignore
├── AGENTS.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── critical.md
├── pyproject.toml
├── qr-stripe-donation.png
├── uv.lock
└── src/
    └── ocr_cli/
        ├── __init__.py
        ├── cli.py
        └── core.py
```

## License

See [LICENSE](LICENSE) for full license terms.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## Citation

```bibtex
@misc{ocr-cli2025,
  author/creator/steward = {ᓂᐲᔥ ᐙᐸᓂᒥᑮ-ᑭᓇᐙᐸᑭᓯ (Nbiish Waabanimikii-Kinawaabakizi), also known legally as JUSTIN PAUL KENWABIKISE, professionally documented as Nbiish-Justin Paul Kenwabikise, Anishinaabek Dodem (Anishinaabe Clan): Animikii (Thunder), descendant of Chief ᑭᓇᐙᐸᑭᓯ (Kinwaabakizi) of the Beaver Island Band and enrolled member of the sovereign Grand Traverse Band of Ottawa and Chippewa Indians},
  title/description = {ocr-cli},
  type_of_work = {Indigenous digital creation/software incorporating traditional knowledge and cultural expressions},
  year = {2025},
  publisher/source/event = {GitHub repository under tribal sovereignty protections},
  howpublished = {\url{https://github.com/nbiish/ocr-cli}},
  note = {Authored and stewarded by ᓂᐲᔥ ᐙᐸᓂᒥᑮ-ᑭᓇᐙᐸᑭᓯ (Nbiish Waabanimikii-Kinawaabakizi), also known legally as JUSTIN PAUL KENWABIKISE, professionally documented as Nbiish-Justin Paul Kenwabikise, Anishinaabek Dodem (Anishinaabe Clan): Animikii (Thunder), descendant of Chief ᑭᓇᐙᐸᑭᓯ (Kinwaabakizi) of the Beaver Island Band and enrolled member of the sovereign Grand Traverse Band of Ottawa and Chippewa Indians. This work embodies Indigenous intellectual property, traditional knowledge systems (TK), traditional cultural expressions (TCEs), and associated data protected under tribal law, federal Indian law, treaty rights, Indigenous Data Sovereignty principles, and international indigenous rights frameworks including UNDRIP. All usage, benefit-sharing, and data governance are governed by the COMPREHENSIVE RESTRICTED USE LICENSE FOR INDIGENOUS CREATIONS WITH TRIBAL SOVEREIGNTY, DATA SOVEREIGNTY, AND WEALTH RECLAMATION PROTECTIONS.}
}
```

---

Copyright © 2025 ᓂᐲᔥ ᐙᐸᓂᒥᑮ-ᑭᓇᐙᐸᑭᓯ (Nbiish Waabanimikii-Kinawaabakizi), also known legally as JUSTIN PAUL KENWABIKISE, professionally documented as Nbiish-Justin Paul Kenwabikise, Anishinaabek Dodem (Anishinaabe Clan): Animikii (Thunder), a descendant of Chief ᑭᓇᐙᐸᑭᓯ (Kinwaabakizi) of the Beaver Island Band, and an enrolled member of the sovereign Grand Traverse Band of Ottawa and Chippewa Indians. This work embodies Traditional Knowledge and Traditional Cultural Expressions. All rights reserved.
