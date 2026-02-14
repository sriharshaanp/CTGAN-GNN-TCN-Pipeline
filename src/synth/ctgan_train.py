from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import pandas as pd
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

def train_ctgan(
    df_train: pd.DataFrame,
    discrete_cols: List[str],
    model_path: str | Path,
    epochs: int = 200,
    batch_size: int = 500,
    embedding_dim: int = 128,
    generator_dim: list[int] = [256, 256],
    discriminator_dim: list[int] = [256, 256],
    verbose: bool = True,
) -> None:
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df_train)

    # force discrete columns
    for c in discrete_cols:
        if c in df_train.columns:
            metadata.update_column(column_name=c, sdtype="categorical")

    synth = CTGANSynthesizer(
        metadata,
        epochs=epochs,
        batch_size=batch_size,
        embedding_dim=embedding_dim,
        generator_dim=tuple(generator_dim),
        discriminator_dim=tuple(discriminator_dim),
        verbose=verbose,
    )
    synth.fit(df_train)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    synth.save(str(model_path))

def load_ctgan(model_path: str | Path) -> CTGANSynthesizer:
    synth = CTGANSynthesizer.load(str(model_path))
    return synth
