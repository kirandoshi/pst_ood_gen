from ood_gen.tasks.mw_base_task.base_data_modifier import BaseDatasetModifier
from ood_gen.tasks.mw_base_task.base_data_modifier import (
    BaseDatasetFormatModifier)

from .assembly_data_generator_config import (
    AssemblyDatasetGeneratorConfiguration)
from .assembly_parser import AssemblyEnvParser
from .assembly_generator_configuration_cleanser import (
    AssemblyDatasetConfigurationCleanser)

class AssemblyDatasetModifier(BaseDatasetModifier):
    """
    Class that modifies the assembly task dataset. Inherits from the 
    BaseDatasetModifier class.
    """
    def __init__(
            self,
            config: AssemblyDatasetGeneratorConfiguration) -> None:
        
        # Set the objects which need to be set before calling the parent class
        # constructor.

        # Set the parser
        self._parser = AssemblyEnvParser(config)

        # Call the parent class constructor
        super().__init__(config, task_name='mw_assembly')

        return None
    
    def _set_cleanser(self) -> None:
        """
        Overwrite the parent class method to set the cleanser for the dataset
        configuration.
        """
        self._cleanser = AssemblyDatasetConfigurationCleanser()

        return None

class AssemblyDatasetFormatModifier(BaseDatasetFormatModifier):
    """
    Class that modifies the assembly task dataset format. Inherits from the
    BaseDatasetFormatModifier class.
    """
    def __init__(
            self,
            config: AssemblyDatasetGeneratorConfiguration) -> None:

        # Call the parent class constructor
        super().__init__(config, task_name='mw_assembly')

        return None
    
    def _set_cleanser(self) -> None:
        """
        Overwrite the parent class method to set the cleanser for the dataset
        configuration.
        """
        self._cleanser = AssemblyDatasetConfigurationCleanser()

        return None
