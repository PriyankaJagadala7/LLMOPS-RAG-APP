from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path
# from deepeval.config.parameter_config import params_config

load_dotenv()


def generate_golden_dataset():
    # Define paths
    ROOT_PATH = Path(__file__).resolve().parent
    DOCS_PATH = ROOT_PATH / "transcripts_cleaned"
    

    def get_docs_path(dataset_dir: Path | str) -> list[str]:
        """Get the paths of all text documents in the dataset directory."""
        directory_path = Path(dataset_dir)
        if not directory_path.exists() or not directory_path.is_dir():
            return []
        return [path.as_posix() for path in directory_path.glob("*.txt")]

    # create configs
    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=0.6,
        max_quality_retries=2,
        critic_model="gpt-5.4-mini",
    )

    # create evolution config
    evolution_config = EvolutionConfig(
        evolutions={
            Evolution.COMPARATIVE: 0.2,
            Evolution.MULTICONTEXT: 0.1,
            Evolution.CONCRETIZING: 0.3,
            Evolution.CONSTRAINED: 0.4,
        },
        num_evolutions=2,
    )

    context_config = ContextConstructionConfig(
        critic_model="gpt-5.4-mini",
        max_contexts_per_document=1,
        context_quality_threshold=0.7,
        max_context_length=2048,
        chunk_overlap=200,
    )

    document_paths = get_docs_path(DOCS_PATH)
    if not document_paths:
        raise FileNotFoundError(f"No .txt documents found in {DOCS_PATH}")

    synthesizer = Synthesizer(
        model="gpt-5.4-mini",
        max_concurrent=2,
        filtration_config=filtration_config,
        evolution_config=evolution_config,
    )

    synthesizer.generate_goldens_from_docs(
        document_paths=document_paths,
        max_goldens_per_context=2,
        context_construction_config=context_config,
    )

    GOLDENS_DIR = ROOT_PATH / "goldens"
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    synthesizer.save_as(
        file_type="json",
        directory=GOLDENS_DIR.as_posix(),
        file_name="golden_dataset",
    )


if __name__ == "__main__":
    generate_golden_dataset()