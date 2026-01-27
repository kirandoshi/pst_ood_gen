import logging

from ood_gen.tasks.pusht.pusht_data_generator_config_manager \
    import PushTGeneratorConfigurationManager
from ood_gen.tasks.mw_pick_place.data_generator_config_manager \
    import PickPlaceGeneratorConfigurationManager
from ood_gen.tasks.mw_assembly.assembly_data_generator_config_manager \
    import AssemblyGeneratorConfigurationManager
from ood_gen.tasks.pusht_real.pusht_real_generator_config_manager \
    import PushTRealGeneratorConfigurationManager

def main():
    # Setup python logging module
    logging.basicConfig(format='%(asctime)s | %(name)s | %(levelname)s | %(message)s', 
        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
    
    # Set configs
    # datagen_config = PushTGeneratorConfigurationManager()
    datagen_config = PushTRealGeneratorConfigurationManager()
    # datagen_config = PickPlaceGeneratorConfigurationManager()
    # datagen_config = AssemblyGeneratorConfigurationManager()

    # Get generator
    data_generator = datagen_config.generator_class(
        datagen_config.config)
    
    # Generate and save data
    data_generator.generate_and_save_data()
    return None

if __name__ == "__main__":
    main()