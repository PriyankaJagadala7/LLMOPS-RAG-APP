from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

def generate_golden_dataset():
    # Define paths
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DOCS_PATH = PROJECT_ROOT / "data" / "processed"
    GOLDENS_DIR = PROJECT_ROOT / "data" / "evaluation" / "goldens"

    # create the directory
    GOLDENS_DIR.mkdir(exist_ok=True, parents=True)

    def get_docs_path(dataset_dir):
        """Get the paths of all text documents in the dataset directory."""
        directory_path = Path(dataset_dir)

        if not directory_path.is_dir():
            raise FileNotFoundError(f"Docs directory not found: {directory_path.resolve()}")

        paths = sorted(directory_path.glob("*.txt"))

        return [p.as_posix() for p in paths]

    # create configs
    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=0.6,
        max_quality_retries=1,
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
        max_context_length=3,
        max_retries=2,
        chunk_overlap= 30,
        chunk_size=300
    )

    # create the synthesizer
    synthesizer = Synthesizer(
        model="gpt-5.4-mini",
        max_concurrent=2,
        filtration_config=filtration_config,
        evolution_config=evolution_config,
    )
    # generate goldens from the documents
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=get_docs_path(DOCS_PATH),
        max_goldens_per_context=1,
        context_construction_config=context_config,
    )

    synthesizer.save_as(
        file_type="json",
        directory=GOLDENS_DIR.as_posix(),
        file_name="goldens_dataset_final",
    )


if __name__ == "__main__":
    generate_golden_dataset()