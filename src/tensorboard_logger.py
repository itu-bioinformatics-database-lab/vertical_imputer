import os

from torch.utils.tensorboard import SummaryWriter

from src.imputer.model_generator import KFoldModelGenerator


class TensorboardLogger:
    def __init__(self, model_generator: KFoldModelGenerator, verbose: bool = True):
        """Initialize the TensorboardLogger.

        Args:
            model_generator (KFoldModelGenerator): The model generator object.
            verbose (bool): Whether to display verbose output.
        """
        self.TENSORBOARD_LOGS_PATH = os.path.join("src", "logs")

        self.model_generator = model_generator
        self.verbose = verbose
        self.writer = None

        self._init_tensorboard()

    def _init_tensorboard(self):
        """Initialize TensorBoard."""
        model_tensorboard_log_path = os.path.join(
            self.TENSORBOARD_LOGS_PATH, self.model_generator.data_manager.study_name
        )

        self.writer = SummaryWriter(log_dir=model_tensorboard_log_path)
        # Uncomment the following lines if you want to add the model graph
        # self.writer.add_graph(
        #     model=self.model_generator.vae,
        #     input_to_model=torch.randn([10, self.model_generator.vae.n_features]),
        # )

        if self.verbose:
            print(f"###################-TENSORBOARD LOGGER-###################")

    def _end_tensorboard(self):
        """Close TensorBoard writer."""
        self.writer.close()

    def record_tensorboard(self):
        """Record train and test metrics to TensorBoard."""
        model_name = self.model_generator.create_fname(
            self.model_generator.data_manager.study_name, self.model_generator.epochs
        )[:-3]

        train_metrics = self.model_generator.train_losses_map
        test_metrics = self.model_generator.test_map

        # Log training metrics
        for fold, losses in train_metrics.items():
            # Group losses by epoch
            group_size = len(self.model_generator.data_manager)
            epochs = int(len(losses) / group_size)

            for epoch_index in range(epochs):
                start_index = epoch_index * group_size
                end_index = start_index + group_size
                average_loss = sum(losses[start_index:end_index]) / group_size
                self.writer.add_scalar(
                    f"{model_name} - Fold {fold} - Train Loss",
                    average_loss,
                    epoch_index,
                )

        # Log test metrics
        for fold, metric_dict in test_metrics.items():
            for metric_name, metric_list in metric_dict.items():
                for iteration, metric_value in enumerate(metric_list):
                    self.writer.add_scalar(
                        f"{model_name} - Fold {fold} - Test {metric_name}",
                        metric_value,
                        iteration,
                    )

        if self.verbose:
            print(f"TENSORBOARD LOGGER: Recording completed.")

        self._end_tensorboard()
