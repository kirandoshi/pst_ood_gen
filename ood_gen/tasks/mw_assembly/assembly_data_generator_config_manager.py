import logging
from typing import Dict, Any

from .assembly_data_generator import AssemblyGenerator
from .assembly_data_modifier import AssemblyDatasetModifier
from .assembly_data_modifier import AssemblyDatasetFormatModifier
from .assembly_data_generator_config \
    import AssemblyDatasetGeneratorConfiguration

logger = logging.getLogger(__name__)

class AssemblyGeneratorConfigurationManager():

    def __init__(self,
                 cfg: Dict[str, Any] = None) -> None:
        logger.info('INIT: Setting up dataset generator configuration.')

        if cfg is None:
            self.config = AssemblyDatasetGeneratorConfiguration()
        else:
            self.config = AssemblyDatasetGeneratorConfiguration(**cfg)
        
        if self.config.generate_new_dataset:
            self.generator_class = AssemblyGenerator
        elif self.config.copy_to_replay_buffer_format:
            self.generator_class = AssemblyDatasetFormatModifier
        else:
            self.generator_class = AssemblyDatasetModifier

        self._modify_config()

        return None
    
    def _modify_config(self) -> None:
        assert self.generator_class is not None, \
            'Generator class is not set.'

        return None