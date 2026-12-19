from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from src.app.rag_workflow import graph
from pathlib import Path
from logging import getLogger, StreamHandler, Formatter, INFO

load_dotenv()
def generate_evaluation_dataset():
    # create the logger
    logger = getLogger(name="Dataset Logger")
    # add stream handler
    handler = StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(INFO)
    # add formatter
    formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(fmt=formatter)

    # define paths
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    GOLDENS_PATH = (PROJECT_ROOT/ "data"/ "evaluation"/ "goldens"/ "golden_dataset_final.json")
    EVALUATION_DATA_DIR = PROJECT_ROOT / "data" / "evaluation" / "eval_dataset"

    # create dir
    EVALUATION_DATA_DIR.mkdir(exist_ok=True, parents=True)

    # dataset to read goldens from
    golden_dataset = EvaluationDataset()
    golden_dataset.add_goldens_from_json_file(file_path=GOLDENS_PATH)

    # dataset to hold produced test cases
    eval_dataset = EvaluationDataset()

    for count, golden in enumerate(golden_dataset.goldens, start=1):
        final_state = graph.invoke({"query": golden.input})
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=final_state.get("response"),
            expected_output=golden.expected_output,
            retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs")]
        )
        eval_dataset.add_test_case(test_case=test_case)
        logger.log(level=INFO, msg=f"Added test case no. {count}")

    eval_dataset.save_as(
        file_type="json",
        directory=EVALUATION_DATA_DIR,
        file_name="evaluation_dataset_final",
        include_test_cases=True
    )

if __name__ == "__main__":
    generate_evaluation_dataset()


