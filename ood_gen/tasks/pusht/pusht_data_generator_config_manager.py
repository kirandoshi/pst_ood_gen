import logging
from typing import Dict, Any

from ood_gen.tasks.pusht.pusht_data_generator_config import PushTDatasetGenConfig

from .pusht_data_generator import PushTGeneratorBase
from .pusht_data_generator import PushTAdditionalDemonstrationGenerator
from .pusht_legacy_data_modifier import PushTDeltaActionModifier
from .pusht_legacy_data_modifier import PushTFrameModifier
from .pusht_data_modifier import PushTTestInitialStateModifier
from .pusht_data_modifier import PushTDatasetModifier
from .pusht_data_modifier import PushTFormatModifier

logger = logging.getLogger(__name__)

class PushTGeneratorConfigurationManager():
    
    def __init__(self,
                 cfg: Dict[str, Any] = None) -> None:
        logger.info('INIT: Setting up dataset generator configuration.')

        if cfg is None:
            self.config = PushTDatasetGenConfig()
        else:
            self.config = PushTDatasetGenConfig(**cfg)
        
        legacy = False

        if legacy:
            # self.generator_class = PushTGeneratorBase
            if self.config.delta_action:
                if self.config.object_centric_frame:
                    self.generator_class = PushTFrameModifier
                else:
                    self.generator_class = PushTDeltaActionModifier
            else:
                if self.config.object_centric_frame:
                    self.generator_class = PushTFrameModifier
                else:
                    self.generator_class = PushTGeneratorBase

            if self.config.modify_test_initial_states:
                self.generator_class = PushTTestInitialStateModifier
        else:
            if self.config.generate_new_dataset:
                self.generator_class = PushTGeneratorBase
            elif self.config.add_new_demonstration_data:
                self.generator_class = PushTAdditionalDemonstrationGenerator
            else:
                if self.config.modify_test_initial_states:
                    self.generator_class = PushTTestInitialStateModifier
                elif self.config.copy_to_replay_buffer_format:
                    self.generator_class = PushTFormatModifier
                else:
                    self.generator_class = PushTDatasetModifier

        # Modify config such that it reflects the settings in the dataset 
        # generator class.
        self._modify_config()

        return None
    
    def _modify_config(self) -> None:
        assert self.generator_class is not None, \
            'Generator class is not set.'

        return None
    
