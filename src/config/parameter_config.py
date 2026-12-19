import yaml
from pathlib import Path
from src.config.config_types import Params
import pprint


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT/"params.yaml"
def load_config(params_path:Path | str):
    # load the config file
    with open(PARAMS_PATH, "r") as file:
        yaml_config = yaml.safe_load(file)

        #validate the params
        params_config = Params.model_validate(obj=yaml_config,
                            strict=True)
        return params_config

params_config = load_config(PARAMS_PATH)
#pprint.pprint(params_config.model_dump())
    
    