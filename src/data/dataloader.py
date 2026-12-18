"""DataLoader utilities for transliteration."""

from torch.utils.data import DataLoader

from configs.data_config import DataConfig
from configs.model_config import ModelConfig

from data.collator import TransliterationCollator
from data.dataset import TransliterationDataset


def create_train_val_dataloaders(
    train_dataset: TransliterationDataset,
    val_dataset: TransliterationDataset,
    data_config: DataConfig,
    model_config: ModelConfig,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders."""
    collator = TransliterationCollator(
        src_pad_token_id=model_config.src_pad_token_id,
        tgt_pad_token_id=model_config.tgt_pad_token_id,
    )

    common_args = {
        "batch_size": data_config.batch_size,
        "num_workers": data_config.num_workers,
        "pin_memory": data_config.pin_memory,
        "collate_fn": collator,
    }

    train_loader = DataLoader(
        dataset=train_dataset,
        shuffle=True,
        drop_last=data_config.drop_last,
        **common_args,
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        shuffle=False,
        drop_last=False,
        **common_args,
    )

    return train_loader, val_loader


def create_test_dataloader(
    test_dataset: TransliterationDataset,
    data_config: DataConfig,
    model_config: ModelConfig,
) -> DataLoader:
    """Create a test DataLoader."""
    collator = TransliterationCollator(
        src_pad_token_id=model_config.src_pad_token_id,
        tgt_pad_token_id=model_config.tgt_pad_token_id,
    )

    return DataLoader(
        dataset=test_dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=data_config.num_workers,
        pin_memory=data_config.pin_memory,
        collate_fn=collator,
    )
