import logging

from .pusht_real_generator_config import PushTRealDatasetGeneratorConfiguration
from .pusht_real_data_modifier import PushTRealDatasetFormatModifier
from .pusht_real_data_modifier import PushTRealAddGoalOrientationModifier
from .pusht_real_data_modifier import PushTRealCreateInitialStates

logger = logging.getLogger(__name__)

##############################################################################
# A hard-coded modifier to add a target fixed orientation quaternion to already
# existing recorded data. Not in the config because it is a one-off modification.
##############################################################################
ADD_GOAL_ORIENTATION_QUATERNION = False

class PushTRealGeneratorConfigurationManager():

    def __init__(
            self,
            cfg: dict = None
        ) -> None:
        logger.info('INIT: Setting up dataset generator configuration.')

        if cfg is None:
            self.config = PushTRealDatasetGeneratorConfiguration()
        else:
            self.config = PushTRealDatasetGeneratorConfiguration(**cfg)

        # Override if this is used
        if ADD_GOAL_ORIENTATION_QUATERNION:
            self.generator_class = PushTRealAddGoalOrientationModifier
            return None
        
        if self.config.copy_to_replay_buffer_format:
            self.generator_class = PushTRealDatasetFormatModifier
            logger.info(
                'Using PushTRealDatasetFormatModifier to convert recorded '
                'data to replay buffer (zarr) format.'
            )
            if self.config.generate_initial_states:
                raise NotImplementedError(
                    'Cannot generate initial states when converting to '
                    'replay buffer format.'
                )
        elif self.config.generate_initial_states:
            self.generator_class = PushTRealCreateInitialStates
        else:
            raise NotImplementedError(
                'Only conversion to replay buffer format (zarr) is supported '
                'for PushTReal datasets.'
            )

        return None