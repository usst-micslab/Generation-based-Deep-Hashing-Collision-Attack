class TrainingOptions:
    """
    Configuration options for the training
    """

    def __init__(self,
                 batch_size: int, test_batch: int,
                 validation_folder: str,
                 runs_folder: str,
                 experiment_name: str):
        self.batch_size = batch_size
        self.test_batch = test_batch
        self.validation_folder = validation_folder
        self.runs_folder = runs_folder
        self.experiment_name = experiment_name


class HiDDenConfiguration():
    """
    The HiDDeN network configuration.
    """

    def __init__(self, H: int, W: int, L: int
                 ):
        self.H = H
        self.W = W
        self.L = L
