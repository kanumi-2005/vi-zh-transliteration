"""Evaluate the Hán-Việt transliteration Transformer."""

import torch
from pathlib import Path

from configs.data_config import DataConfig
from configs.model_config import ModelConfig
from configs.training_config import TrainingConfig
from configs.evaluation_config import EvaluationConfig

from data.corpus import Corpus
from data.vocabulary import Vocabulary
from data.dataset import TransliterationDataset
from data.dataloader import create_test_dataloader
from data.candidate_set import CandidateSet

from models.transformer import Transformer
from models.candidate_masked_transformer import CandidateMaskedTransformer

from evaluation.evaluator import Evaluator


def main() -> None:
    """Run model evaluation on the test dataset."""
    data_config = DataConfig()
    training_config = TrainingConfig()
    evaluation_config = EvaluationConfig()

    device = torch.device(training_config.device)

    # Load vocabulary.
    vocab = Vocabulary()
    vocab.load(data_config.vocab_path)

    # Initialize model configuration.
    model_config = ModelConfig(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
    )

    # Load test corpus.
    test_corpus = Corpus()
    test_corpus.load_jsonl(data_config.test_path)

    # Create test dataset.
    test_dataset = TransliterationDataset(
        samples=[
            {"zh": entry.zh, "vi": entry.vi}
            for entry in test_corpus.entries
        ],
        vocab=vocab,
        direction=evaluation_config.direction,
    )

    # Create test DataLoader.
    test_loader = create_test_dataloader(
        test_dataset=test_dataset,
        data_config=data_config,
        model_config=model_config,
    )

    # Initialize base model.
    base_model = Transformer(model_config)

    # Load candidate set.
    candidate_set = CandidateSet(
        data_config.candidate_set_path
    )

    # Initialize candidate-masked model.
    model = CandidateMaskedTransformer(
        model=base_model,
        candidate_set=candidate_set,
        vocab=vocab,
    ).to(device)

    # Load checkpoint.
    checkpoint_path = Path(evaluation_config.checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state_dict'."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    print(f"Checkpoint epoch : {checkpoint.get('epoch')}")
    print(f"Global step      : {checkpoint.get('global_step')}")
    print(f"Validation loss  : {checkpoint.get('val_loss')}")

    # Initialize evaluator.
    evaluator = Evaluator(
        model=model,
        vocab=vocab,
        device=device,
        max_length=evaluation_config.max_seq_len,
        decoding_strategy=evaluation_config.decoding_strategy,
        beam_size=evaluation_config.beam_size,
        length_penalty=evaluation_config.length_penalty,
        bleu_tokenize=evaluation_config.bleu_tokenize,
    )

    # Evaluate model.
    results = evaluator.evaluate(test_loader)

    print("\n========== Test Results ==========")
    print(f"Direction       : {evaluation_config.direction}")
    print(f"Decoding        : {evaluation_config.decoding_strategy}")
    print(f"Max sequence len: {evaluation_config.max_seq_len}")

    if evaluation_config.decoding_strategy == "beam_search":
        print(f"Beam size       : {evaluation_config.beam_size}")
        print(f"Length penalty  : {evaluation_config.length_penalty}")

    print(f"Test Loss       : {results['loss']:.4f}")
    print(f"BLEU            : {results['bleu']:.4f}")
    print("==================================")


if __name__ == "__main__":
    main()
