"""Train the Hán-Việt transliteration Transformer."""

import argparse

from configs.data_config import DataConfig
from configs.model_config import ModelConfig
from configs.training_config import TrainingConfig

from data.corpus import Corpus
from data.vocabulary import Vocabulary
from data.dataset import TransliterationDataset
from data.dataloader import create_train_val_dataloaders
from data.candidate_set import CandidateSet

from models.transformer import Transformer
from models.candidate_masked_transformer import CandidateMaskedTransformer

from training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train the Hán-Việt transliteration Transformer."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the training pipeline."""
    args = parse_args()

    # Load configurations.
    data_config = DataConfig()
    training_config = TrainingConfig()

    # Load vocabulary.
    vocab = Vocabulary()
    vocab.load(data_config.vocab_path)

    # Load processed corpora.
    train_corpus = Corpus()
    train_corpus.load_jsonl(data_config.train_path)

    val_corpus = Corpus()
    val_corpus.load_jsonl(data_config.val_path)

    # Create datasets.
    train_dataset = TransliterationDataset(
        samples=[
            {"zh": entry.zh, "vi": entry.vi}
            for entry in train_corpus.entries
        ],
        vocab=vocab,
        direction=data_config.direction,
    )

    val_dataset = TransliterationDataset(
        samples=[
            {"zh": entry.zh, "vi": entry.vi}
            for entry in val_corpus.entries
        ],
        vocab=vocab,
        direction=data_config.direction,
    )

    # Initialize model configuration.
    model_config = ModelConfig(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
    )

    # Create DataLoaders.
    train_loader, val_loader = create_train_val_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        data_config=data_config,
        model_config=model_config,
    )

    # Load candidate set.
    candidate_set = CandidateSet(data_config.candidate_set_path)

    # Initialize model.
    base_model = Transformer(model_config)

    model = CandidateMaskedTransformer(
        model=base_model,
        candidate_set=candidate_set,
        vocab=vocab,
    )

    # Initialize trainer.
    trainer = Trainer(
        model=model,
        config=training_config,
        pad_id=vocab.pad_id,
    )

    # Start training.
    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
