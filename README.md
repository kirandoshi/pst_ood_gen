# Problem Space Transformations for Out-of-Distribution Generalisation in Behavioural Cloning

Code for the paper [`Problem Space Transformations for Out-of-Distribution Generalisation in Behavioural Cloning`](https://arxiv.org/abs/2411.04056).

Authors: Kiran Doshi, Marco Bagatella, Stelian Coros.

## Installation

Step 1:
Clone repository 
```bash
git clone https://github.com/kirandoshi/pst_ood_gen.git
cd pst_ood_gen
```

Step 2:
Create a new pip environment
```bash
python3 -m venv venv
```

Step 3: 
Install dependencies for the repository in your new environment
```bash
source venv/bin/activate
pip install -r requirements.txt
```

Step 4: 
To run the experiments which use the metaworld environments, you need to install
the metaworld package. We use a modified version of the environments which 
requires this forked version of the metaworld package.

```bash
pip install git+https://github.com/kirandoshi/Metaworld
```

Step 5: 
Substep a:
If you just want to use the package and run the scripts in `scripts`, install 
into your env
```bash
pip install .
```
Substep b:
If you also want to be able to modify the package to devlop use 
```bash
pip install -e .
```

Finished.

## Repo structure
- `ood_gen/` : main package code
- `scripts/` : scripts to run experiments

ood_gen includes modules for:
- models
    - contains MLP and diffusion policy models
- trainers
    - contains trainer classes for training diffusion policies and MLP policies
-tasks
    - contains all code related to the tasks used in the experiments
    - this includes the code to generate training data (either scripted policies
      or a script to generate data from human demonstrations using a GUI depending
      on the task)
    - the evaluation code for the tasks
    - the "parser" classes which apply the transformations to the observations 

The main transformation code is in `ood_gen/transformations.py` and the 
transformations are applied to the problem spaces of each task using the 
"parser" classes in each task's directory.

## Generating training data

To generate data for the tasks, run 
```bash
python scripts/main_dataset.py 
```
and edit the script to choose the task config you want to generate data for.
To control the parameters of data generation for each task, edit the
'[task_name]_data_generator_config.py' file in each task's directory.
The data will be saved in the `data/` directory at the root of the repo in a 
subdirectory corresponding to the task name.

## Training models

To train models for the tasks, run 
```bash
python scripts/train.py 
```
this will run the training and the subsequent evaluation of the trained model.
Edit the script to specify the config path to use. Config files for the experiments
are in the `configs/` directory in each task's subdirectory.

## Evaluating models
For mw_pick_place, mw_assembly and pusht tasks evaluation is done automatically
in the simulation environment after training is complete. This is handled by the
train script.
For the pusht_real task, evaluation is done on a real robot after training.
This needs to be done manually and the ALOHA system needs to be installed and
set up for this (see [here](https://github.com/tonyzhaozh/aloha)).

## Citation
If you find this code useful in your research, please consider citing the paper:
```bibtex
@article{doshi2024problem,
  title={Problem Space Transformations for Out-of-Distribution Generalisation in Behavioural Cloning},
  author={Doshi, Kiran and Bagatella, Marco and Coros, Stelian},
  journal={arXiv preprint arXiv:2411.04056},
  year={2024}
  url={https://arxiv.org/abs/2411.04056}
}
```