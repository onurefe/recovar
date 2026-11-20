import pandas as pd
import tensorflow as tf
from os import makedirs
from recovar import BATCH_SIZE, earthquake_score
from kfold_environment import KFoldEnvironment
import numpy as np
from directory import *

class KFoldTester:
    def __init__(
        self,
        exp_name,
        representation_learning_model_class,
        train_dataset,
        test_dataset,
        split,
        epochs,
    ):
        self.exp_name = exp_name
        self.representation_learning_model_class = representation_learning_model_class
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.split = split
        self.epochs = epochs

        self.representation_learning_model_name = representation_learning_model_class().name
        self._add_test_environment()

    def test(
        self,
    ):
        exp_results_dir = self._get_exp_results_dir()

        makedirs(exp_results_dir, exist_ok=True)
        __, __, __, predict_gen = self.test_environment.get_generators(self.split)

        for epoch in self.epochs:
            model = self._load_representation_learning_model(epoch)
            scores = self._predict(model, predict_gen)
            self._save_score_file(scores, epoch)

        __, __, metadata = self.test_environment.get_split_metadata(self.split)
        self._save_meta_file(metadata)

    def _predict(self, model, predict_gen):
        outputs = []
        n_batches = predict_gen.__len__()
        for i in range(n_batches):
            x = np.asarray(predict_gen.__getitem__(i))
            y = earthquake_score(model.aligned_representations(x))
            print(f"Prediction completed:{i}/{n_batches}")
            outputs.append(y)

        output = np.concatenate(outputs, axis=0)
        return output

    def _save_score_file(self, scores, epoch):
        score_file_path = get_exp_results_score_file_path(
            self.exp_name,
            self.representation_learning_model_name,
            self.train_dataset,
            self.test_dataset,
            self.split,
            epoch
        )

        df_score = pd.DataFrame({"eq_probabilities":scores})
        df_score.to_csv(score_file_path)

    def _save_meta_file(self, metadata):
        meta_file_path = get_exp_results_meta_file_path(
            self.exp_name,
            self.representation_learning_model_name,
            self.train_dataset,
            self.test_dataset,
            self.split,
        )

        metadata.to_csv(meta_file_path)

    def _load_representation_learning_model(self, epoch):
        model = self.representation_learning_model_class()

        model.compile(
            optimizer=tf.keras.optimizers.Adam(),
            metrics=[],
        )

        model(tf.random.normal(shape=(BATCH_SIZE, model.N_TIMESTEPS, model.N_CHANNELS)))

        model.load_weights(
            get_checkpoint_path(
                self.exp_name,
                self.representation_learning_model_name,
                self.train_dataset,
                self.split,
                epoch,
            )
        )

        return model

    def _add_test_environment(self):
        self.test_environment = KFoldEnvironment(self.test_dataset)

    def _get_exp_results_dir(self):
        return get_exp_results_dir(
            self.exp_name,
            self.representation_learning_model_name,
            self.train_dataset,
            self.test_dataset,
            self.split,
        )
