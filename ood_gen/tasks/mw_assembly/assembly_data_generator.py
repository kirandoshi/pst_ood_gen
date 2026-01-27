from metaworld.policies.sawyer_assembly_v2_policy import \
    SawyerAssemblyV2Policy

from ood_gen.tasks.mw_base_task.base_data_generator import BaseMWEnvsGenerator

from .assembly_env import SawyerNutAssemblyEnvV2Modified
from .assembly_generator_configuration_cleanser \
    import AssemblyDatasetConfigurationCleanser
from .assembly_data_generator_config \
    import AssemblyDatasetGeneratorConfiguration

class AssemblyGenerator(BaseMWEnvsGenerator):
    """
    Generator for the assembly task. Inherits from the BaseMWEnvsGenerator 
    class.
    """
    def __init__(self, config: AssemblyDatasetGeneratorConfiguration) -> None:

        # Set the environment to the SawyerNutAssemblyEnvV2Modified class
        self._env = SawyerNutAssemblyEnvV2Modified(
            render_mode=config.render_mode,
            camera_name=config.camera_name,
        )

        # Set the policy
        self._policy = SawyerAssemblyV2Policy()

        self._env_name = 'sawyer_assembly_peg'

        super().__init__(config, task_name='mw_assembly')

    def _set_cleanser(self) -> None:
        """
        Set the cleanser for the dataset configuration.
        """
        self._cleanser = AssemblyDatasetConfigurationCleanser()

        return None
