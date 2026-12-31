"""Start here. Runs the whole pipeline in order by calling the other files.

In a terminal, from the backend folder:    python -m pipeline.main
From other code:                           from pipeline import main; main.run()
"""

from . import settings
from .chatgpt import CHATGPT, chatgpt_generate
from .features import prepare_features
from .gates import interactive
from .prompts import Cancelled, ask
from .ranking import recommend_models
from .report import EXPORTS, save_run, show_result
from .review import review_results


def choose_data():
    """Step 1. Load the CSV, confirm Gates A and B, then clean and split."""
    return interactive(generate=chatgpt_generate if settings.USE_CHATGPT else None)


def prepare_data(result, overrides=None):
    """Step 2. Prepare train and test for models.

    overrides changes a decision, for example {"age": {"blanks": "mean"}}, or names an earlier decisions.json.
    """
    try:
        prepare_features(result, overrides or {})
    except Cancelled:
        print("Stopped. The clean train and test files are still available.")
    except ValueError as exc:
        print("Box 2 could not finish.", exc)


def compare_models(result):
    """Step 3. Compare models, tune the best two and test once. A second call shows the same result."""
    try:
        if recommend_models(result):
            print("\nNext • run step 4 to review the results")
    except Cancelled:
        print("Stopped before the test set was used. The prepared files are still available.")
    except ValueError as exc:
        print("Box 3 could not finish.", exc)


def check_results(result):
    """Step 4. Gate C: accept the results, or change a decision and run again."""
    try:
        review_results(result)
    except Cancelled:
        print("Stopped. The results are not confirmed. You can run this step again.")
    except ValueError as exc:
        print("Gate C could not finish.", exc)


def save_results(result):
    """Step 5. Save one ZIP and return its path. Colab also downloads it."""
    if result is None:
        return None
    include = "all"
    if result.ready:
        if not result.review.get("confirmed"):
            print("Gate C is not confirmed yet. The report will say so. Run step 4 to review the results.")
        print("all = every file • linear or tree = only that version • report = no data tables")
        try:
            include = ask("What should the ZIP contain?", "all", EXPORTS)
        except Cancelled:
            print("Saving everything.")
    archive = save_run(result, include=include)
    if CHATGPT["calls"]:
        print(f"ChatGPT in this session • {CHATGPT['calls']} requests • {CHATGPT['tokens']:,} tokens")
    print("Saved", archive.resolve())
    print("The ZIP contains your data and decisions. Keep it private.")
    try:
        from google.colab import files

        files.download(str(archive))
    except ImportError:
        pass
    except Exception as exc:
        print("Download the saved ZIP from the Files panel.", type(exc).__name__)
    return archive


def run():
    """All steps, one after the other."""
    result = choose_data()
    if result is None:
        return None
    prepare_data(result)
    if result.ready:
        compare_models(result)
        check_results(result)
    save_results(result)
    show_result(result)
    return result


if __name__ == "__main__":
    run()
