import torch
from torch.nn.modules.container import ParameterDict

def write_parameter_dict_to_str(params: ParameterDict,
                        indent_level: int = 0) -> str:
    """
    Write the content of a (nested) ParameterDict to an indented string.

    Add an indent for each nested level.
    """
    indent = '    ' * indent_level
    params_str = ''
    for key, value in params.items():
        if isinstance(value, ParameterDict):
            params_str += f'{indent}{key}:\n'
            params_str += write_parameter_dict_to_str(value, indent_level + 1)
        else:
            # Only have the value of the parameter
            if isinstance(value, torch.nn.parameter.Parameter):
                params_str += f'{indent}{key}: {value.data}\n'
            else:
                params_str += f'{indent}{key}: {value}\n'

    return params_str