import logging
import time

import torch
from torch.utils.data import DataLoader
import numpy as np
import wandb 
from tqdm import tqdm

from ood_gen.models.diffusion_policy.ema_model import EMAModel
from ood_gen.configuration import Configuration
from ood_gen.trainers.base_trainer import BaseTrainer
from ood_gen.policies.diffusion_transformer_policy import (
    DiffusionTransformerLowdimPolicy)

class DiffusionTransformerTrainer(BaseTrainer):
    """
    Trainer class for the diffusion transformer.

    Reimplementation of https://github.com/real-stanford/diffusion_policy.
    """
    def __init__(self,
                 model: DiffusionTransformerLowdimPolicy,
                 optimizer: torch.optim,
                 config: Configuration,
                 train_dataloader: DataLoader,
                 validation_dataloader: DataLoader = None,
                 test_dataloader: DataLoader = None,
                 lr_scheduler: any = None,
                 ema: EMAModel = None,
                 ema_model: DiffusionTransformerLowdimPolicy = None) -> None:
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
        
        # EMA Model
        self.ema_model = ema_model
        # Set to device 
        if self.ema_model is not None:
            self.ema_model.to(self.device)
        self.ema = ema

        self.log_step = int(np.sqrt(len(train_dataloader)))
        self.max_mini_batch_count = len(train_dataloader)

        self.global_step = 0

        # Save one traning batch into for evaluation purposes
        self._train_sampling_batch = None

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
            
            if self._train_sampling_batch is None:
                self._train_sampling_batch = batch

            # Push tensor to device
            input, target = batch
            input = input.to(self.device)
            target = target.to(self.device)

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Batch to device time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Compute loss
            raw_loss = self.compute_loss((input, target))
            loss = raw_loss / self.config.model_cfg.gradient_accumulate_every
            loss.backward()

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Loss mechanics time: {time.time() - last_time:.4f}')
                last_time = time.time()

            # Update network weights
            if ((self.global_step 
                 % self.config.model_cfg.gradient_accumulate_every) == 0):
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            if self.with_lr_scheduler:
                                self.lr_scheduler.step()

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Optimizer step time: {time.time() - last_time:.4f}')
                last_time = time.time()
            
            # update ema
            if self.config.model_cfg.use_ema:
                self.ema.step(self.model)

            # Update the to be logged loss variables
            train_loss = loss.item()
            raw_loss_cpu = raw_loss.item()

            # Log losses to wandb during epoch training too
            if mini_batch_count % self.log_step == 0:
                if self.with_lr_scheduler:
                    lr_log_value = self.lr_scheduler.get_last_lr()[0]
                else:
                    # lr_log_value = self.optimizer.param_groups[0]['lr']
                    lr_log_value = -1

                results = {'train_loss': raw_loss_cpu,
                           'global_step': self.global_step,
                           'epoch': epoch,
                           'lr': lr_log_value}
                step = epoch * self.max_mini_batch_count + mini_batch_count
                wandb.log(results, step=step)

            self.global_step += 1

            # Increment mini batch count
            mini_batch_count += 1

            if self.logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f'Logging time: {time.time() - last_time:.4f}')
                loop_end = time.time()

        # Finished iterating the dataloader

        # Log the epoch training losses
        results = {'train_loss': train_loss}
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
        results['lr'] = self.optimizer.param_groups[0]['lr']

        # Log to wandb after the validation switch to add them
        wandb.log(results, step=step)

        return results
    
    def _validate_epoch(self) -> dict:
        policy = self.model
        if self.config.model_cfg.use_ema:
            policy = self.ema_model

        policy.eval()

        # Validation loop

        # Initialize loss variables
        val_loss = 0.0

        max_mini_batch_count = len(self.validation_dataloader)

        with torch.no_grad():
            for batch in tqdm(self.validation_dataloader, leave=False):
                # Push tensor to device
                input, target = batch
                input = input.to(self.device)
                target = target.to(self.device)

                # Evaluate loss
                loss = self.compute_loss((input, target))

                # Update the to be logged loss variables
                val_loss += loss.item()
        
        # Pack the results into a dictionary
        if max_mini_batch_count > 0:
            val_loss = val_loss / max_mini_batch_count
        results = {'loss': val_loss}

        return results
    
    def _additional_evaluation_epoch(self, epoch: int) -> dict:
        policy = self.model
        if self.config.model_cfg.use_ema:
            policy = self.ema_model

        policy.eval()

        # TODO: Add env rollouts

        # Run diffusion sampling on the validation set
        # ATTENTION: This is done differently in the original code
        # There they take one random batch from the training set, and apply the 
        # following to that batch. Here we apply it to the whole validation set.
        val_prediction_loss = []
        with torch.no_grad():
            for batch in tqdm(self.validation_dataloader, leave=False):
                input, target = batch
                input = input.to(self.device)
                target = target.to(self.device)

                # Pack obs into a dict for the policy
                obs_dict = {'obs': input}

                policy_pred = policy.predict_action(obs_dict)

                if self.config.model_cfg.pred_action_steps_only:
                    pred_action = policy_pred['action']
                    start = self.config.model_cfg.n_obs_steps - 1
                    end = start + self.config.model_cfg.n_action_steps
                    target = target[:, start:end]
                else:
                    pred_action = policy_pred['action_pred']
                
                # Compute loss
                mse = torch.nn.functional.mse_loss(pred_action, target)
                val_prediction_loss.append(mse.item())

        prediction_accuracy = np.mean(val_prediction_loss)
        results = {'validation_set_prediction_accuracy': prediction_accuracy}

        # Run diffusion sampling on one training batch 
        # (This should be more or less the same as in the original implementation)
        with torch.no_grad():
            input, target = self._train_sampling_batch
            input = input.to(self.device)
            target = target.to(self.device)

            # Pack obs into a dict for the policy
            obs_dict = {'obs': input}

            policy_pred = policy.predict_action(obs_dict)

            if self.config.model_cfg.pred_action_steps_only:
                pred_action = policy_pred['action']
                start = self.config.model_cfg.n_obs_steps - 1
                end = start + self.config.model_cfg.n_action_steps
                target = target[:, start:end]
            else:
                pred_action = policy_pred['action_pred']
            
            # Compute loss
            mse = torch.nn.functional.mse_loss(pred_action, target)
            train_prediction_loss = mse.item()

        results['train_batch_prediction_accuracy'] = train_prediction_loss

        step = ((epoch + 1) * self.max_mini_batch_count) - 1

        # Log to wandb after the validation switch to add them
        wandb.log(results, step=step)

        return results
     
    def compute_loss(self, batch):
        # Call the policy's compute_loss
        return self.model.compute_loss(batch)
