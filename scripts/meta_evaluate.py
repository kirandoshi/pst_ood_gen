import logging

from pathlib import Path
from typing import Dict, List

from dataclasses import asdict

from ood_gen.configuration import Configuration, Task
from ood_gen.experiment_manager import ExperimentManagerFromExpID
from ood_gen.setup_evaluator import (get_evaluation_dataloaders,
                                     get_meta_evaluation_function)
from ood_gen.utils.utils import (
    get_time_stamp_str, 
    get_meta_eval_output_folder_path
)

########################
# How to use this script
########################
# To compare the output of the evaluation of multiple experiments, run this 
# script. The experiments to be compared are to be specified in the dict along 
# with the group it should belong to. Only the dataloaders of each experiment
# are gather, not the model itself. All model specific evaluation has to occur
# in the evaluation function of the model. This meta evaluation script is only
# for comparing the results of the evaluation which are stored in text based
# files.
# The following variables have to be set:
# - TASK: The task to be evaluated. This has to be a string that is a key in the
#         Task enum.
# - EXP_DICT: A dictionary with the group name as key and a list of experiment
#             ids as values. The experiment ids are the ids of the experiments
#             that are to be compared. The experiment ids are the names of the
#             folders in the experiments folder.
# - PAPER_PLOTS: A boolean that specifies if the plots should be in the format
#                for the paper. If True, the plots will be saved in the paper
#                format. If False, the plots will be saved in the normal format.

PAPER_PLOTS = False

########################
# MLP policy
########################
# TASK = 'PICK_PLACE'
# EXP_DICT = {
#     'BASELINE': ["PICK_PLACE_20240908_225730","PICK_PLACE_20240908_225102","PICK_PLACE_20240908_224429","PICK_PLACE_20240908_223730","PICK_PLACE_20240908_223040","PICK_PLACE_20240908_222351","PICK_PLACE_20240908_221707","PICK_PLACE_20240908_221004"],
#     'T1': ["PICK_PLACE_20240908_235338","PICK_PLACE_20240908_234636","PICK_PLACE_20240908_233938","PICK_PLACE_20240908_233237","PICK_PLACE_20240908_232526","PICK_PLACE_20240908_231821","PICK_PLACE_20240908_231059","PICK_PLACE_20240908_230404"],
#     'T2': ["PICK_PLACE_20240909_003755","PICK_PLACE_20240909_003247","PICK_PLACE_20240909_002625","PICK_PLACE_20240909_002127","PICK_PLACE_20240909_001607","PICK_PLACE_20240909_001038","PICK_PLACE_20240909_000530","PICK_PLACE_20240909_000018"],
# }

# TASK = 'ASSEMBLY'
# EXP_DICT = {
#     'BASELINE': ["ASSEMBLY_20240917_142134","ASSEMBLY_20240917_141156","ASSEMBLY_20240917_140214","ASSEMBLY_20240917_120254","ASSEMBLY_20240917_115337","ASSEMBLY_20240917_114408","ASSEMBLY_20240917_113421","ASSEMBLY_20240917_112434"],
#     'T1': ["ASSEMBLY_20240917_145550","ASSEMBLY_20240917_144339","ASSEMBLY_20240917_143143","ASSEMBLY_20240917_134105","ASSEMBLY_20240917_132928","ASSEMBLY_20240917_131811","ASSEMBLY_20240917_130640","ASSEMBLY_20240917_125535"],
#     'T2': ["ASSEMBLY_20240917_153153","ASSEMBLY_20240917_152036","ASSEMBLY_20240917_150752","ASSEMBLY_20240916_233508","ASSEMBLY_20240916_232357","ASSEMBLY_20240916_231411","ASSEMBLY_20240916_230410","ASSEMBLY_20240916_225312"],
#     }

# New dataset with variable angle
# TASK = 'ASSEMBLY'
# EXP_DICT = {
#     'BASELINE': ["ASSEMBLY_20250221_183037","ASSEMBLY_20250221_182655","ASSEMBLY_20250221_182313","ASSEMBLY_20250221_181932","ASSEMBLY_20250221_181550","ASSEMBLY_20250221_181209","ASSEMBLY_20250221_180829","ASSEMBLY_20250221_180456"],
#     'T1': ["ASSEMBLY_20250221_183107","ASSEMBLY_20250221_182726","ASSEMBLY_20250221_182346","ASSEMBLY_20250221_182005","ASSEMBLY_20250221_181622","ASSEMBLY_20250221_181242","ASSEMBLY_20250221_180901","ASSEMBLY_20250221_180525"],
#     'T2': ["ASSEMBLY_20250221_183207","ASSEMBLY_20250221_182831","ASSEMBLY_20250221_182454","ASSEMBLY_20250221_182118","ASSEMBLY_20250221_181720","ASSEMBLY_20250221_181343","ASSEMBLY_20250221_181008","ASSEMBLY_20250221_180635"],
# }

# Old Dataset
# TASK = 'PUSH_T'
# EXP_DICT = {
#     'BASELINE': ["PUSH_T_20240925_191859","PUSH_T_20240925_190033","PUSH_T_20240925_184225","PUSH_T_20240925_182408","PUSH_T_20240925_180559","PUSH_T_20240925_173808","PUSH_T_20240925_171912","PUSH_T_20240925_170028","PUSH_T_20240925_164115","PUSH_T_20240925_162203"],
#     'T1': ["PUSH_T_20240926_010514","PUSH_T_20240926_004630","PUSH_T_20240926_002821","PUSH_T_20240926_000956","PUSH_T_20240925_235144","PUSH_T_20240925_233355","PUSH_T_20240925_231539","PUSH_T_20240925_225729","PUSH_T_20240925_223931","PUSH_T_20240925_222153"],
#     'T2': ["PUSH_T_20240926_040722","PUSH_T_20240926_034852","PUSH_T_20240926_033016","PUSH_T_20240926_031200","PUSH_T_20240926_025333","PUSH_T_20240926_023529","PUSH_T_20240926_021750","PUSH_T_20240926_015951", "PUSH_T_20240926_014156","PUSH_T_20240926_012340"],
# }

# New Dataset
# TASK = 'PUSH_T'
# EXP_DICT = {
#     'BSL': ["PUSH_T_20250215_170748","PUSH_T_20250215_164104","PUSH_T_20250215_161406","PUSH_T_20250215_154712","PUSH_T_20250215_152018","PUSH_T_20250215_145321","PUSH_T_20250215_142637","PUSH_T_20250215_140114"],
#     'T1': ["PUSH_T_20250215_205441","PUSH_T_20250215_202836","PUSH_T_20250215_200306","PUSH_T_20250215_193648","PUSH_T_20250215_191025","PUSH_T_20250215_184432","PUSH_T_20250215_181832","PUSH_T_20250215_175258"],
#     'T2': ["PUSH_T_20250215_172726","PUSH_T_20250215_170123","PUSH_T_20250215_163542","PUSH_T_20250215_160911","PUSH_T_20250215_154326","PUSH_T_20250215_151711","PUSH_T_20250215_145140","PUSH_T_20250215_142547"],
# }

# Comparing different lambda settings
# TASK = 'PUSH_T'
# EXP_DICT = {
#     'T2_90': ["PUSH_T_20250225_205259","PUSH_T_20250225_204643","PUSH_T_20250225_204044"],
#     'T2_120': ["PUSH_T_20250225_211153","PUSH_T_20250225_210532","PUSH_T_20250225_205921"],
#     'T2_150': ["PUSH_T_20250215_151711","PUSH_T_20250215_145140","PUSH_T_20250215_142547"],
#     'T2_180': ["PUSH_T_20250225_213138","PUSH_T_20250225_210643","PUSH_T_20250225_204055"],
#     'T2_210': ["PUSH_T_20250225_224447","PUSH_T_20250225_221945","PUSH_T_20250225_215557"],
# }

########################
# Diffusion policy
########################
########################
# PUSH_T
########################
# Old Dataset
# TASK = 'PUSH_T'
# EXP_DICT = {
#     'BASELINE': ["PUSH_T_20241213_032130","PUSH_T_20241212_213528","PUSH_T_20241212_154858","PUSH_T_20241212_100302","PUSH_T_20241212_041959","PUSH_T_20241211_223557","PUSH_T_20241211_165803"],
#     'T1': ["PUSH_T_20241215_174023","PUSH_T_20241215_081217","PUSH_T_20241214_225012","PUSH_T_20241214_132123","PUSH_T_20241214_035728","PUSH_T_20241213_183556","PUSH_T_20241213_090859"],
#     'T2': ["PUSH_T_20241221_065609","PUSH_T_20241220_212240","PUSH_T_20241220_115058","PUSH_T_20241220_021926","PUSH_T_20241219_164504","PUSH_T_20241219_071536","PUSH_T_20241218_214040"]
# }

# New Dataset
# TASK = 'PUSH_T'
# EXP_DICT = {
#     'BASELINE': ["PUSH_T_20250204_001918","PUSH_T_20250203_134108","PUSH_T_20250131_135059","PUSH_T_20250131_042304","PUSH_T_20250130_175851"],
#     'T1': ["PUSH_T_20250204_020942","PUSH_T_20250203_133509","PUSH_T_20250131_194929","PUSH_T_20250131_083721","PUSH_T_20250130_210004"],
#     'T2': ["PUSH_T_20250203_133120","PUSH_T_20250203_133011","PUSH_T_20250130_165450","PUSH_T_20250130_044253","PUSH_T_20250129_165733"],
# }

# Comparing different epoch settings
# TASK = 'PUSH_T'
# EXP_DICT = {
#     'BSL_S_ND': ["PUSH_T_20250130_093802","PUSH_T_20250130_012434","PUSH_T_20250129_170422"],
#     'BSL_L_ND': ["PUSH_T_20250131_135059","PUSH_T_20250131_042304","PUSH_T_20250130_175851"],
#     'T1_S_ND': ["PUSH_T_20250130_114755","PUSH_T_20250130_021913","PUSH_T_20250129_170121"],
#     'T1_L_ND': ["PUSH_T_20250131_194929","PUSH_T_20250131_083721","PUSH_T_20250130_210004"],
#     'T2_S_ND': ["PUSH_T_20250130_104201","PUSH_T_20250130_015121","PUSH_T_20250129_165637"],
#     'T2_L_ND': ["PUSH_T_20250130_165450","PUSH_T_20250130_044253","PUSH_T_20250129_165733"],
# }

# Comparing peformance over dataset size
# TASK = 'PUSH_T'
# EXP_DICT = {
#     # 'T2_100': ["PUSH_T_20250130_165450","PUSH_T_20250130_044253","PUSH_T_20250129_165733"],
#     # 'T2_75': ["PUSH_T_20250204_163922","PUSH_T_20250204_035803","PUSH_T_20250203_161041"],
#     # 'T2_50': ["PUSH_T_20250206_133733","PUSH_T_20250205_214517","PUSH_T_20250205_053310"],
#     # 'T2_25': ["PUSH_T_20250206_103005","PUSH_T_20250205_102318","PUSH_T_20250204_102644"],
#     'BSLN_100':["PUSH_T_20250131_135059","PUSH_T_20250131_042304","PUSH_T_20250130_175851"],
#     'BSLN_75': ["PUSH_T_20250204_122320","PUSH_T_20250204_015740","PUSH_T_20250203_161335"], 
#     'BSLN_50': ["PUSH_T_20250205_221853","PUSH_T_20250205_104404","PUSH_T_20250204_225239"],
#     'BSLN_25': ["PUSH_T_20250205_113452","PUSH_T_20250204_225108","PUSH_T_20250204_102951"],
# }

# Comparing different lambda settings
# TASK = 'PUSH_T'
# EXP_DICT = {
# 	'T2_90': ["PUSH_T_20250208_163153","PUSH_T_20250208_043014","PUSH_T_20250207_170732"],
# 	'T2_120': ["PUSH_T_20250210_040321","PUSH_T_20250209_161947","PUSH_T_20250209_043810"],
# 	'T2_150': ["PUSH_T_20250130_165450","PUSH_T_20250130_044253","PUSH_T_20250129_165733"],
# 	'T2_180': ["PUSH_T_20250208_134916","PUSH_T_20250208_030849","PUSH_T_20250207_170824"],
#     # 'T2_210': ["PUSH_T_20250209_214548","PUSH_T_20250209_110635","PUSH_T_20250209_002828"],
#     'T2_210': ["PUSH_T_20250225_040051","PUSH_T_20250224_165812","PUSH_T_20250224_165342"],
#     # 'T2_240': ["PUSH_T_20250224_165951","PUSH_T_20250224_165419"],
# }

########################
# PICK_PLACE
########################

# TASK = 'PICK_PLACE'
# EXP_DICT = {
#     'BASELINE': ["PICK_PLACE_20250116_003724","PICK_PLACE_20250115_220758","PICK_PLACE_20250115_195335","PICK_PLACE_20250115_174124","PICK_PLACE_20250114_145357"],
#     # 'T1': ["PICK_PLACE_20250117_225304","PICK_PLACE_20250117_133259","PICK_PLACE_20250117_035323","PICK_PLACE_20250116_191757","PICK_PLACE_20250116_103200"],
#     # 'T2': ["PICK_PLACE_20250116_111737","PICK_PLACE_20250116_110320","PICK_PLACE_20250115_163749","PICK_PLACE_20250114_231815","PICK_PLACE_20250114_174122"],
#     # 'T2_SD': ["PICK_PLACE_20250117_204859", "PICK_PLACE_20250118_204914", "PICK_PLACE_20250119_024400", "PICK_PLACE_20250119_085302"],
#     'T1': ["PICK_PLACE_20250121_191920","PICK_PLACE_20250121_174424","PICK_PLACE_20250121_093927","PICK_PLACE_20250120_230825","PICK_PLACE_20250120_181229"],
#     'T2': ["PICK_PLACE_20250120_151805", "PICK_PLACE_20250120_152054", "PICK_PLACE_20250120_232150", "PICK_PLACE_20250120_234642", "PICK_PLACE_20250121_085139"]
# }

########################
# ASSEMBLY
########################

# TASK = 'ASSEMBLY'
# EXP_DICT = {
#     'BASELINE': ["ASSEMBLY_20250118_083447","ASSEMBLY_20250118_010710","ASSEMBLY_20250117_171117","ASSEMBLY_20250117_093406","ASSEMBLY_20250116_200337"],
#     # 'T1_bug':["ASSEMBLY_20250118_082716","ASSEMBLY_20250117_211532","ASSEMBLY_20250117_210911","ASSEMBLY_20250117_103823","ASSEMBLY_20250117_103124"],
#     'T1': ["ASSEMBLY_20250122_013437","ASSEMBLY_20250121_231909","ASSEMBLY_20250121_170745","ASSEMBLY_20250121_180455","ASSEMBLY_20250121_131119"],
#     # 'T2_bug': ["ASSEMBLY_20250117_171252","ASSEMBLY_20250117_054608","ASSEMBLY_20250117_053733","ASSEMBLY_20250116_192721","ASSEMBLY_20250116_192329"],
#     'T2': ["ASSEMBLY_20250120_164418", "ASSEMBLY_20250120_164653", "ASSEMBLY_20250121_024858", "ASSEMBLY_20250121_014505", "ASSEMBLY_20250121_104827"]
# }

# # New dataset with variable angle
# TASK = 'ASSEMBLY'
# EXP_DICT = {
#     'BASELINE': ["ASSEMBLY_20250219_000425","ASSEMBLY_20250218_235332","ASSEMBLY_20250218_175327","ASSEMBLY_20250218_175244","ASSEMBLY_20250218_143301"],
#     'T1': ["ASSEMBLY_20250220_051546","ASSEMBLY_20250220_045819","ASSEMBLY_20250219_165935","ASSEMBLY_20250219_165843","ASSEMBLY_20250219_164812"],
#     # 'T2_SD': ["ASSEMBLY_20250219_153534","ASSEMBLY_20250219_043952","ASSEMBLY_20250219_043717","ASSEMBLY_20250218_192107","ASSEMBLY_20250218_191850"],
#     'T2': ["ASSEMBLY_20250221_085422","ASSEMBLY_20250221_084828","ASSEMBLY_20250221_083846","ASSEMBLY_20250220_213059","ASSEMBLY_20250220_213014"]
# }

########################
# Combined plot (MLP and Diffusion)
########################
# TASK = 'PUSH_T'

# EXP_DICT = {
#     'BSLN_MLP': ["PUSH_T_20240925_191859","PUSH_T_20240925_190033","PUSH_T_20240925_184225","PUSH_T_20240925_182408","PUSH_T_20240925_180559","PUSH_T_20240925_173808","PUSH_T_20240925_171912","PUSH_T_20240925_170028","PUSH_T_20240925_164115","PUSH_T_20240925_162203"],
#     'BSLN_DIFF': ["PUSH_T_20241213_032130","PUSH_T_20241212_213528","PUSH_T_20241212_154858","PUSH_T_20241212_100302","PUSH_T_20241212_041959","PUSH_T_20241211_223557","PUSH_T_20241211_165803"],
#     'T1_MLP': ["PUSH_T_20240926_010514","PUSH_T_20240926_004630","PUSH_T_20240926_002821","PUSH_T_20240926_000956","PUSH_T_20240925_235144","PUSH_T_20240925_233355","PUSH_T_20240925_231539","PUSH_T_20240925_225729","PUSH_T_20240925_223931","PUSH_T_20240925_222153"],
#     'T1_DIFF': ["PUSH_T_20241215_174023","PUSH_T_20241215_081217","PUSH_T_20241214_225012","PUSH_T_20241214_132123","PUSH_T_20241214_035728","PUSH_T_20241213_183556","PUSH_T_20241213_090859"],
#     'T2_MLP': ["PUSH_T_20240926_040722","PUSH_T_20240926_034852","PUSH_T_20240926_033016","PUSH_T_20240926_031200","PUSH_T_20240926_025333","PUSH_T_20240926_023529","PUSH_T_20240926_021750","PUSH_T_20240926_015951", "PUSH_T_20240926_014156","PUSH_T_20240926_012340"],
#     'T2_DIFF': ["PUSH_T_20241221_065609","PUSH_T_20241220_212240","PUSH_T_20241220_115058","PUSH_T_20241220_021926","PUSH_T_20241219_164504","PUSH_T_20241219_071536","PUSH_T_20241218_214040"],
# }

def meta_evaluate(
        task: Task,
        config_dict: dict[str, Configuration],
        plot_save_dir: Path,
        experiment_dict: Dict[str, List[str]],
) -> None:
    
    evaluation_fn = get_meta_evaluation_function(task)
    dataloaders_dict = {}
    for group, config in config_dict.items():
        dataloaders_dict[group] = get_evaluation_dataloaders(config)
    # dataloaders = get_evaluation_dataloaders(config_dict)
    
    # Run evaluation
    evaluation_fn(dataloaders_dict, plot_save_dir, experiment_dict, PAPER_PLOTS)

    return None

def check_val_dataset_configs(config_list: List[Configuration]) -> None:
    """
    Check that the configurations are the same.
    """
    for i, config in enumerate(config_list):
        config = asdict(config.validation_dataset_cfg)
        for j, other_config in enumerate(config_list):
            if i < j:
                other_config = asdict(other_config.validation_dataset_cfg)                
                for key, value in config.items():
                    if value != other_config[key]:
                        raise ValueError(f'Configurations are not the same. '
                                         f'Key: {key}, Value: {value}, '
                                         f'Other Value: {other_config[key]}')

    return None

def main(debug: bool = True):
    # Setup python logging module
    logging.basicConfig(format=('%(asctime)s | %(name)s | %(levelname)s | '
                                ' %(message)s'), 
        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)

    # Welcome statements
    logging.info("OOD say hello!")
    logging.info("Code running.")

    SAVE_LOC_PARENT = get_meta_eval_output_folder_path()

    # Get configs 
    configs = {}
    experiment_managers = {}
    for group, exp_list in EXP_DICT.items():
        config_l = []
        exp_man_l = []
        for exp in exp_list:
            exp_id_dict = {'experiment_id': exp,
                           'task': TASK}
            experiment_manager = ExperimentManagerFromExpID(
                exp_id_dict, create_plot_dir=False)
            config = experiment_manager.get_config()
            config_l.append(config)
            exp_man_l.append(experiment_manager)
        # Check that all validation dataset configurations are the same 
        # for each group
        check_val_dataset_configs(config_l)
        configs[group] = config_l
        experiment_managers[group] = exp

    config_for_meta_evaluation = {}
    for group, config_list in configs.items():
        # All configs are the same, so just take the first one
        config_for_meta_evaluation[group] = config_list[0]

    experiment_manager_for_meta_evaluation = {}
    for group, exp_list in experiment_managers.items():
        experiment_manager_for_meta_evaluation[group] = exp_list[0]
        
    # Run evaluation per group
    for group, experiment_list in EXP_DICT.items():
        save_dir_name = TASK + '_' + group + '_' + get_time_stamp_str()
        save_dir = SAVE_LOC_PARENT / save_dir_name
        save_dir.mkdir(parents=False, exist_ok=True)
        # Write text file with the experiment ids
        with open(save_dir / 'experiment_ids.txt', 'w') as f:
            for exp in experiment_list:
                f.write(exp + '\n')

        # Package single group data into dict to keep the function signature
        single_config_dict = {group: config_for_meta_evaluation[group]}
        single_exp_dict = {group: experiment_list}

        meta_evaluate(
            Task[TASK],
            single_config_dict,
            save_dir,
            single_exp_dict
        )
    
    logging.info("Evaluation per group done.")

    # Run evaluation across groups
    save_dir_name = TASK + '_ACROSS_GROUPS_' + get_time_stamp_str()
    save_dir = SAVE_LOC_PARENT / save_dir_name
    save_dir.mkdir(parents=False, exist_ok=True)
    # Write text file with the experiment ids
    with open(save_dir / 'experiment_ids.txt', 'w') as f:
        for group, exp_list in EXP_DICT.items():
            for exp in exp_list:
                f.write('Experiment: ' + exp + ' Group: ' + group + '\n')
    
    meta_evaluate(
        Task[TASK],
        config_for_meta_evaluation,
        save_dir,
        EXP_DICT)
    
    logging.info("Evaluation across groups done.")

    return None

if __name__ == '__main__':
    main()