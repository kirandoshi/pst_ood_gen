from ood_gen.configuration import ModelType, Configuration

def use_multi_step(config: Configuration) -> bool:
    """
    Determine if the model uses multi-step input or not.

    Parameters
    ----------
    config : DataclassType
        Config object for the model.

    Returns
    -------
    bool
        True if the model uses multi-step input, False otherwise.
    """
    if config.model_type == ModelType.MLP:
        return False
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        if (config.model_cfg.n_action_steps > 1
                or config.model_cfg.n_obs_steps > 1):
            return True
        else:
            return False
    else:
        raise ValueError(f"Model type {config.model_type} not supported in"
                         f"{use_multi_step.__name__}")