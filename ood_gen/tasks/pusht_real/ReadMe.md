# Getting data for PushT Real Robot Task
First record data on the real robot setup using the aloha repo. Follow 
instructions there. 
Then copy the recorded data to a folder in the `data/pusht_real/` folder, give 
it a timestamp name. 
Then we create a dataset format which is compatible with our training pipeline.
This is done by setting the `load_data_time_stamp` field in the `PushTRealDatasetGeneratorConfiguration` class in 
`pusht_real_generator_config.py`. This will convert the data to a dataset in 
the replay buffer format which is saved as a zarr file. 
*Important*: Currently only a dataset which is compatible with the diffusion
model training pipeline is implemented.

## Environment Explanation
The recorded data saves the observations from the real environment. The 
environment is implemented a bit hacky, where next to all observations an 
additional field `obs_concat` is saved which contains the concatenated 
observations in one numpy array, while most of the data is saved a second time
in its named field.
This is not compatible with our training pipeline, so the concat field was 
added to the env.
The concat field concatenates all observations except for the image, which
is thus not retained for the transformed training dataset.
The data modifier thus loads the action and the `obs_concat` field and saves 
the `obs_concat` field as `obs` in the new dataset.