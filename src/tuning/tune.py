"""Tune hyperparameters for the Hán-Việt transliteration Transformer."""

from configs.data_config import DataConfig
from configs.model_config import ModelConfig
from configs.training_config import TrainingConfig
from configs.tuning_config import TuningConfig

from data.corpus import Corpus
from data.vocabulary import Vocabulary
from data.dataset import TransliterationDataset
from data.dataloader import create_train_val_dataloaders
from data.candidate_set import CandidateSet

from models.transformer import Transformer
from models.candidate_masked_transformer import CandidateMaskedTransformer

from tuning.tuner import tune_hyperparameters
from tuning.report import save_tuning_report


def main() -> None:
    """Run the hyperparameter tuning pipeline."""

    # Load configurations.
    data_config = DataConfig()
    training_config = TrainingConfig()
    tuning_config = TuningConfig()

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

    # Define model factory.
    def model_factory():
        """Create a new candidate-masked Transformer."""

        base_model = Transformer(model_config)

        return CandidateMaskedTransformer(
            model=base_model,
            candidate_set=candidate_set,
            vocab=vocab,
        )

    # Run hyperparameter tuning.
    study = tune_hyperparameters(
        train_loader=train_loader,
        val_loader=val_loader,
        model_factory=model_factory,
        base_config=training_config,
        tuning_config=tuning_config,
        pad_id=vocab.pad_id,
    )

    # Save tuning report.
    save_tuning_report(
        study=study,
        output_dir=tuning_config.output_dir,
    )

    # Display tuning results.
    print("\n========== Hyperparameter Tuning Results ==========")

    print(f"Direction       : {data_config.direction}")
    print(f"Total trials    : {len(study.trials)}")
    print(f"Best trial      : {study.best_trial.number}")
    print(f"Best val loss   : {study.best_value:.6f}")

    print("\nBest hyperparameters:")

    for name, value in study.best_params.items():
        print(f"{name:20}: {value}")

    print(f"\nReport saved to: {tuning_config.output_dir}")


if __name__ == "__main__":
    main()
