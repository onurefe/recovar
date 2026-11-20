from recovar import RepresentationLearningMultipleAutoencoder

from kfold_trainer import KfoldTrainer

MODEL_CLASS = RepresentationLearningMultipleAutoencoder

# Should be stead, instance, or any custom dataset defined in settings.json
DATASETS = ["MERGED_fixed"]

# Splits to train. Use range(KFOLD_SPLITS) from config to train every fold.
SPLITS = [0]

# Number of epochs
NUM_EPOCHS = 20

# For all splits, train the model over defined datasets.
for train_dataset in DATASETS:
    for split in SPLITS:
        kfold_trainer = KfoldTrainer(
            f"exp_{train_dataset}",
            MODEL_CLASS,
            train_dataset,
            split,
            epochs=NUM_EPOCHS,
        )
        kfold_trainer.train()
