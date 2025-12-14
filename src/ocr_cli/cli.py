"""CLI interface for OCR tool."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from ocr_cli import __version__
from ocr_cli.core import PROMPTS, HunyuanOCR

app = typer.Typer(
    name="ocr-cli",
    help="Document OCR using Tencent HunyuanOCR vision-language model.",
    no_args_is_help=True,
)
console = Console()

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"}


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"ocr-cli version {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-v", callback=version_callback, is_eager=True),
    ] = None,
) -> None:
    """OCR CLI - Extract text from images using HunyuanOCR."""
    pass


@app.command()
def process(
    inputs: Annotated[
        list[Path],
        typer.Argument(help="Image file(s) or directory to process"),
    ],
    task: Annotated[
        str,
        typer.Option("--task", "-t", help="OCR task type"),
    ] = "detect",
    prompt: Annotated[
        Optional[str],
        typer.Option("--prompt", "-p", help="Custom prompt (overrides task)"),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output file path (default: stdout)"),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: text, json"),
    ] = "text",
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model path or HuggingFace model ID"),
    ] = "tencent/HunyuanOCR",
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", help="Maximum tokens to generate"),
    ] = 16384,
    recursive: Annotated[
        bool,
        typer.Option("--recursive", "-r", help="Recursively process directories"),
    ] = False,
) -> None:
    """Process image(s) for OCR text extraction."""
    if task not in PROMPTS and not prompt:
        console.print(f"[red]Error:[/red] Unknown task '{task}'. Available: {list(PROMPTS.keys())}")
        raise typer.Exit(1)

    image_files: list[Path] = []
    for input_path in inputs:
        if not input_path.exists():
            console.print(f"[red]Error:[/red] Path not found: {input_path}")
            raise typer.Exit(1)

        if input_path.is_file():
            if input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_files.append(input_path)
            else:
                console.print(f"[yellow]Warning:[/yellow] Skipping unsupported file: {input_path}")
        elif input_path.is_dir():
            pattern = "**/*" if recursive else "*"
            for ext in SUPPORTED_EXTENSIONS:
                image_files.extend(input_path.glob(f"{pattern}{ext}"))

    if not image_files:
        console.print("[red]Error:[/red] No supported image files found.")
        raise typer.Exit(1)

    console.print(f"[blue]Found {len(image_files)} image(s) to process[/blue]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Loading HunyuanOCR model...", total=None)
        try:
            ocr = HunyuanOCR(model_path=model)
            _ = ocr.processor
            _ = ocr.model
        except Exception as e:
            console.print(f"[red]Error loading model:[/red] {e}")
            raise typer.Exit(1) from e

    results: list[dict[str, str]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task_id = progress.add_task(description="Processing images...", total=len(image_files))

        for img_path in image_files:
            progress.update(task_id, description=f"Processing: {img_path.name}")
            try:
                text = ocr.process_image(
                    img_path, prompt=prompt, task=task, max_tokens=max_tokens
                )
                results.append({"file": str(img_path), "text": text, "status": "success"})
            except Exception as e:
                results.append({"file": str(img_path), "text": "", "error": str(e), "status": "error"})
            progress.advance(task_id)

    _output_results(results, output, output_format)


def _output_results(results: list[dict[str, str]], output: Path | None, fmt: str) -> None:
    """Output results in the specified format."""
    if fmt == "json":
        json_output = json.dumps(results, indent=2, ensure_ascii=False)
        if output:
            output.write_text(json_output, encoding="utf-8")
            console.print(f"[green]Results saved to:[/green] {output}")
        else:
            console.print(json_output)
    else:
        output_lines: list[str] = []
        for result in results:
            if result["status"] == "success":
                output_lines.append(f"=== {result['file']} ===")
                output_lines.append(result["text"])
                output_lines.append("")
            else:
                output_lines.append(f"=== {result['file']} ===")
                output_lines.append(f"ERROR: {result.get('error', 'Unknown error')}")
                output_lines.append("")

        text_output = "\n".join(output_lines)
        if output:
            output.write_text(text_output, encoding="utf-8")
            console.print(f"[green]Results saved to:[/green] {output}")
        else:
            console.print(text_output)


@app.command()
def tasks() -> None:
    """List available OCR task types."""
    table = Table(title="Available OCR Tasks")
    table.add_column("Task", style="cyan")
    table.add_column("Description", style="green")
    table.add_column("Prompt", style="dim")

    task_descriptions = {
        "detect": "Detect and recognize text with coordinates (English prompt)",
        "detect_zh": "Detect and recognize text with coordinates (Chinese prompt)",
        "extract": "Extract all text content from image (English prompt)",
        "extract_zh": "Extract all text content from image (Chinese prompt)",
        "parse": "Parse document structure to markdown (English prompt)",
        "parse_zh": "Parse document structure to markdown (Chinese prompt)",
        "translate": "Extract and translate text to English",
        "translate_zh": "Extract and translate text to English (Chinese prompt)",
    }

    for task_name, prompt in PROMPTS.items():
        desc = task_descriptions.get(task_name, "")
        prompt_display = prompt[:60] + "..." if len(prompt) > 60 else prompt
        table.add_row(task_name, desc, prompt_display)

    console.print(table)


@app.command()
def info() -> None:
    """Show model and system information."""
    import torch

    info_text = f"""
[bold]OCR CLI[/bold] v{__version__}

[bold]Model:[/bold] tencent/HunyuanOCR (1B parameters)
[bold]Architecture:[/bold] HunyuanVL Vision-Language Model

[bold]System:[/bold]
  - Python: {sys.version.split()[0]}
  - PyTorch: {torch.__version__}
  - CUDA Available: {torch.cuda.is_available()}
  - MPS Available: {torch.backends.mps.is_available()}

[bold]Supported Formats:[/bold]
  {', '.join(sorted(SUPPORTED_EXTENSIONS))}
"""
    console.print(Panel(info_text, title="System Information"))


if __name__ == "__main__":
    app()
