
from src.config.parameter_config import params_config
import pprint
from pathlib import Path
from dotenv import load_dotenv
import json
from langfuse import get_client
from data.generate_eval_dataset import generate_evaluation_dataset
from data.generate_golden import generate_golden_dataset
from typing import Literal

load_dotenv()

# def flatten_params(params_dict:dict) -> dict:
#     config_dict = {}

#     for key,value in params_dict.items():
#         if isinstance(value,dict):
#             config_dict.update(flatten_params(value))
#         else:
#             if key in config_dict:
#                 raise ValueError(f"duplicate key found: {key}")
#             config_dict[key] = value
#     return config_dict

# #flattened_params = flatten_params(params_config.model_dump())
# print("----------------------------------------flattend config-----------------------------------------------:")
# #pprint.pprint(flattened_params)


# def get_latest_results(dir_path: Path | str):

#     if isinstance(dir_path ,Path):
#         dir_path = Path(dir_path)

#     if not dir_path.is_dir():
#         raise ValueError("Provided path is not a directory")
    
#     filenames = []
#     files = dir_path.glob("*.json")
#     for file in files:
#         filenames.append(file.stem)
    
#     return max(filenames)

# def import_system_prompt(label: str="staging") -> str:
#     langfuse = get_client()
#     sys_prompt = langfuse.get_prompt(
#         name="rag_app_system_prompt",
#         type="text",
#         label=label
#     )
    
#     return sys_prompt.prompt
# print(import_system_prompt(params_config.rag_app.prompt_label))

# def find_mertics_from_results(result_json_path: Path | str) -> dict:
#     metrics = {}

#     with open(result_json_path,"r") as file:
#         metrics_results = json.load(file)["metricsScores"] 

#     for result in metrics_results:
#         metric_name = result["metric"].removesuffix("[GEval]") if "[GEval]" in result["metric"] else result["metric"].strip()
#         metric_scores = result["scores"]
#         avg_scores = round((sum(metric_scores)/len(metric_scores)),2)

#         metrics[metric_name]= avg_scores
#     return metrics





    
# ROOT_PROJECT = Path("/Users/priya/Documents/LLMOPS-RAG-APP")
# EVALUATION_RESULTS_DIR = ROOT_PROJECT / "reports" / "evaluation_results" 
# print(ROOT_PROJECT)
# get_latest_results(EVALUATION_RESULTS_DIR)
# file_name = (EVALUATION_RESULTS_DIR/get_latest_results(EVALUATION_RESULTS_DIR)).as_posix() + ".json"
# print(f"filename: {file_name}")

# pprint.pprint(find_mertics_from_results(file_name))




# def return_code_files():
#     CODE_PATHS = ROOT_PROJECT / "src"
    
#     app_code_path = CODE_PATHS / "app" /"rag_workflow.py"
#     clients_code_path = CODE_PATHS / "app" / "clients.py"
#     vector_store_code_path = CODE_PATHS / "app" / "vector_store.py"
#     eval_data_path = CODE_PATHS / "data" / "generate_eval_dataset.py"
#     evaluation_path = CODE_PATHS / "evals" / "application_evals" / "evaluate_rag_app.py"
#     golden_dataset_path = CODE_PATHS / "data" / "generate_goldens.py"

#     code_files = [app_code_path, clients_code_path, vector_store_code_path, eval_data_path, evaluation_path, golden_dataset_path]
    
#     return [file.as_posix() for file in code_files]

# code_files = return_code_files()
# print(code_files)

def get_artifact_name(artifact_type: Literal["eval_dataset", "golden_dataset"], save_artifact_dir: str) -> tuple[str, str]:
    ROOT_PROJECT = Path("/Users/priya/Documents/LLMOPS-RAG-APP")
    DATA_PATH = ROOT_PROJECT / "data" / "evaluation"
    
    if artifact_type == "eval_dataset":
        artifact_path = (DATA_PATH / "eval_dataset" /  params_config.evaluation_dataset.evaluation_dataset_filename).with_suffix(".json")
        return (artifact_path, save_artifact_dir)
    
    elif artifact_type == "golden_dataset":
        artifact_path = (DATA_PATH / "goldens" /  params_config.golden_dataset.golden_dataset_filename).with_suffix(".json")
        return (artifact_path, save_artifact_dir)

get_artifact_name(params_config.evaluation_dataset.evaluation_dataset_filename)