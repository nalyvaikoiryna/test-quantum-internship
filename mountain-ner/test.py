# test.py
import argparse

from transformers import pipeline


def main():
    """
    Run NER inference using a fine-tuned token classification model.

    The script loads a locally saved model directory (default: "mountain-ner-bert"),
    performs token classification on the provided input text, aggregates subword tokens
    into entity spans, and prints entities above a configurable confidence threshold.
    """
    parser = argparse.ArgumentParser(
        description="Inference script for Mountain NER (token classification)."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="mountain-ner-bert",
        help="Path to the exported model directory (e.g., 'mountain-ner-bert').",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input text to analyze (English text recommended, consistent with training data).",
    )
    parser.add_argument(
        "--min_score",
        type=float,
        default=0.60,
        help="Minimum confidence threshold for reporting predicted entities.",
    )
    args = parser.parse_args()

    # Initialize a token-classification pipeline and merge WordPiece sub-tokens into full spans.
    ner = pipeline(
        task="token-classification",
        model=args.model_path,
        tokenizer=args.model_path,
        aggregation_strategy="simple",
    )

    # Run inference and filter low-confidence predictions.
    predictions = ner(args.text)
    predictions = [p for p in predictions if p["score"] >= args.min_score]

    # Print results in a concise, human-readable format.
    print("Input:", args.text)
    print("-" * 60)

    if not predictions:
        print(f"No entities above min_score={args.min_score:.2f} were found.")
        return

    for p in predictions:
        print(
            f'{p["word"]:<25}  label={p["entity_group"]:<10}  score={p["score"]:.3f}'
        )


if __name__ == "__main__":
    main()
