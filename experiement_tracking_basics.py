import mlflow
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[0]
print("Project Root::",PROJECT_ROOT)
#set the tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000/")

# set experiement name 
mlflow.set_experiment("LLMOPS RAG APP")

# start a run
with mlflow.start_run(run_name="test_run") as run:
    #parameters to tack
    mlflow.log_param("chunk_size",300)
    mlflow.log_param("chunk_overlap",30)
    mlflow.log_param("output_dims", 1024)
    
    #log metrics to track
    mlflow.log_metric("recall", 0.89)
    mlflow.log_metric("Faithfulness",1.00)
    mlflow.log_metric("Answer Relevancy",0.72)

    #artifacts to track
    mlflow.log_artifact(
        local_path=(PROJECT_ROOT / "src" / "app" / "rag_workflow.py").as_posix(),
        artifact_path="code",
    )
    mlflow.log_artifact(
        local_path=(PROJECT_ROOT/ "data"/ "evaluation" / "goldens"   / "goldens_dataset_final.json").as_posix(),
        artifact_path="goldens",
    )