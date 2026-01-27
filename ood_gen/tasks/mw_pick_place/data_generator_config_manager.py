import logging
from typing import Dict, Any

from .pick_place_data_generator import PickPlaceGenerator
from .pick_place_data_modifier import PickPlaceDatasetModifier
from .pick_place_data_modifier import PickPlaceDatasetFormatModifier
from .data_generator_config import PickPlaceDatasetGeneratorConfiguration

logger = logging.getLogger(__name__)

class PickPlaceGeneratorConfigurationManager():

    def __init__(self,
                 cfg: Dict[str, Any] = None) -> None:
        logger.info('INIT: Setting up dataset generator configuration.')

        if cfg is None:
            self.config = PickPlaceDatasetGeneratorConfiguration()
        else:
            self.config = PickPlaceDatasetGeneratorConfiguration(**cfg)
        
        if self.config.generate_new_dataset:
            self.generator_class = PickPlaceGenerator
        elif self.config.copy_to_replay_buffer_format:
            self.generator_class = PickPlaceDatasetFormatModifier
        else:
            self.generator_class = PickPlaceDatasetModifier

        self._modify_config()

        return None
    
    def _modify_config(self) -> None:
        assert self.generator_class is not None, \
            'Generator class is not set.'

        return None