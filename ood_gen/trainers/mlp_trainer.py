# Inspired by https://github.com/victoresque/pytorch-template
import logging
import time
from typing import Any

import numpy as np
import torch
import wandb
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ood_gen.configuration import Configuration
from ood_gen.trainers.base_trainer import BaseTrainer

class MLPTrainer(BaseTrainer):
    """
    Trainer class
    """

    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim,
                 config: Configuration,
                 train_dataloader: DataLoader,
                 validation_dataloader: DataLoader = None,
                 test_dataloader: DataLoader = None,
                 lr_scheduler: Any = None) -> None:
        super().__init__(model, optimizer, config, lr_scheduler=lr_scheduler)

        # Save data loaders
        self.train_dataloader = train_dataloader

        if validation_dataloader is not None:
            self.validation_dataloader = validation_dataloader
            self.with_validation = True
        else:
            self.with_validation = False

        if test_dataloader is not None:
            self.test_dataloader = test_dataloader
            self.with_testing = True
        else:
            self.with_testing = False

        # Define your loss function
        self.loss_fn = torch.nn.MSELoss()

        self.log_step = int(np.sqrt(len(train_dataloader)))
        self.max_mini_batch_count = len(train_dataloader)

        return None

    def _train_epoch(self, epoch: int) -> dict:
        """
        See base class.
        """

        # Set model to training mode
        self.model.train()

        # Initialize loss variables
        train_loss = 0.0

        # Log the code execution time
        if self.logger.isEnabledFor(logging.DEBUG):
            loop_end = time.time()

        mini_batch_count = 0

        # Iterate the dataloader
        for batch in tqdm(self.train_dataloader, leave=False):
            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(f'Batch load time: {time.time() - loop_end:.4f}')
                last_time = time.time()

            # Push tensor to device
            input, target = batch
            input = input.to(self.device)
            target = target.to(self.device)

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Batch to device time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Forward pass
            output = self._model_forward(input)

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Forward pass time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Evaluate loss
            loss = self.loss_fn(output, target)

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Loss evaluation time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Clear previous gradients
            self.optimizer.zero_grad()

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Zero grad time: {time.time() - last_time:.4f}')
                last_time = time.time()

            loss.backward()

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Backward pass time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Update network weights
            self.optimizer.step()

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Optimizer step time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Update the to be logged loss variables
            train_loss = loss.item()

            # Log losses to wandb during epoch training too
            if mini_batch_count % self.log_step == 0:
                results = {'loss': train_loss}
                step = epoch * self.max_mini_batch_count + mini_batch_count
                wandb.log(results, step=step)

            # Increment mini batch count
            mini_batch_count += 1

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Logging time: {time.time() - last_time:.4f}')
                loop_end = time.time()

        # Finished iterating the dataloader

        # Log the epoch training losses
        results = {'loss': train_loss}
        step = ((epoch + 1) * self.max_mini_batch_count) - 1

        # If we have a validation dataloader, run validation
        if self.with_validation:
            validation_results = self._validate_epoch()

            # Add validation results to the training results and update key
            for key in validation_results:
                results[f'val_{key}'] = validation_results[key]

        if self.with_testing:
            test_results = self._test_epoch()

            # Add test results to the other results and update key
            for key in test_results:
                results[f'test_{key}'] = test_results[key]

        # If we have a learning rate scheduler, step it
        if self.with_lr_scheduler:
            self.lr_scheduler.step()

        # Add the lr to the results
        # TODO Kiran: Make sure this is the correct lr
        results['lr'] = self.optimizer.param_groups[0]['lr']

        # Log to wandb after the validation switch to add them
        wandb.log(results, step=step)

        return results

    def _model_forward(self, x: torch.Tensor) -> Any:
        """
        Forward pass for the model.
        """

        # Forward pass
        full_output = self.model(x)

        return full_output

    def _validate_epoch(self) -> Any:
        """
        One epoch of validation.
        """

        # Set the model to evaluation mode
        self.model.eval()

        # Initialize loss variables
        test_loss = 0.0

        max_mini_batch_count = len(self.validation_dataloader)

        with torch.no_grad():
            for batch in tqdm(self.validation_dataloader, leave=False):
                input, target = batch

                # Push tensor to device
                input = input.to(self.device)
                target = target.to(self.device)

                # Forward pass
                output = self._model_forward(input)

                # Evaluate loss
                loss = self.loss_fn(output, target)

                test_loss += loss.item()


        # Pack the results into a dictionary
        results = {'loss': test_loss / max_mini_batch_count}

        return results

    def _test_epoch(self) -> Any:
        """
        One epoch of testing.
        """

        # Set the model to evaluation mode
        self.model.eval()

        # Initialize loss variables
        test_loss = 0.0

        max_mini_batch_count = len(self.test_dataloader)

        with torch.no_grad():
            for batch in tqdm(self.test_dataloader, leave=False):
                input, target = batch

                # Push tensor to device
                input = input.to(self.device)
                target = target.to(self.device)

                # Forward pass
                output = self._model_forward(input)

                # Evaluate loss
                loss = self.loss_fn(output, target)

                test_loss += loss.item()


        # Pack the results into a dictionary
        results = {'loss': test_loss / max_mini_batch_count}

        return results