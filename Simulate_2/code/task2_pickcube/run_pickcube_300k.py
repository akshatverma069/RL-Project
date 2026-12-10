import os
import sys
import shutil
import subprocess
from pathlib import Path
from datetime import datetime


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

STEPS = 300_000
SEED = 1
SEED_STEPS = 1_000

EVAL_FREQ = 5_000
EVAL_EPISODES = 10

SAVE_EVERY = 50_000

BATCH_SIZE = 256
BUFFER_SIZE = 300_000

ITERATIONS = 6
NUM_SAMPLES = 512
NUM_ELITES = 64
NUM_PI_TRAJS = 24

CHECKPOINT = (
    ROOT / "checkpoints" /
    "mt70-19M-pickcube-adapted-39d.pt"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

FINETUNE_DIR = (
    ROOT / "runs" /
    "pickcube_ft_39d_300k_seed1"
)

SCRATCH_DIR = (
    ROOT / "runs" /
    "pickcube_scratch_39d_300k_seed1"
)

FINETUNE_LOG = (
    ROOT / "logs" /
    "pickcube_ft_39d_300k_seed1.log"
)

SCRATCH_LOG = (
    ROOT / "logs" /
    "pickcube_scratch_39d_300k_seed1.log"
)


# ============================================================
# ENVIRONMENT VARIABLES
# ============================================================

CHILD_ENV = os.environ.copy()

python_path = str(ROOT / "tdmpc2")

existing_python_path = CHILD_ENV.get("PYTHONPATH", "")

CHILD_ENV["PYTHONPATH"] = (
    python_path
    + (os.pathsep + existing_python_path
       if existing_python_path else "")
)

CHILD_ENV["VK_ICD_FILENAMES"] = CHILD_ENV.get(
    "VK_ICD_FILENAMES",
    "/usr/share/vulkan/icd.d/nvidia_icd.json",
)

CHILD_ENV["PYTHONUNBUFFERED"] = "1"


# ============================================================
# ARCHIVE PREVIOUS PICKCUBE RESULTS
# ============================================================

def archive_previous_results():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    archive_dir = (
        ROOT / "archive" /
        f"pickcube_previous_{timestamp}"
    )

    locations = ["runs", "logs", "plots"]

    items = []

    for location in locations:

        directory = ROOT / location

        if not directory.exists():
            continue

        for item in directory.glob("pickcube*"):
            items.append((location, item))

    if not items:
        print("\nNo previous PickCube outputs found.")
        return

    archive_dir.mkdir(parents=True, exist_ok=False)

    print("\n========== ARCHIVING PREVIOUS RESULTS ==========")

    for location, item in items:

        destination_dir = archive_dir / location
        destination_dir.mkdir(parents=True, exist_ok=True)

        destination = destination_dir / item.name

        shutil.move(str(item), str(destination))

        print(f"Archived: {location}/{item.name}")

    print("\nPrevious results moved to:")
    print(archive_dir)

    print(
        "\nOriginal checkpoints in checkpoints/ "
        "have NOT been deleted or modified."
    )


# ============================================================
# VALIDATE CONFIGURATION BEFORE STARTING
# ============================================================

def validate_setup():

    print("\n========== PRE-FLIGHT VALIDATION ==========")

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Fine-tuning checkpoint not found: {CHECKPOINT}"
        )

    print("Fine-tuning checkpoint:", CHECKPOINT)

    scripts = [
        ROOT / "finetune_pickcube_online.py",
        ROOT / "train_pickcube_scratch.py",
    ]

    for script in scripts:

        if not script.is_file():
            raise FileNotFoundError(script)

        source = script.read_text()

        required = [
            'obs_shape={"state": (39,)}',
            'action6[3] *= -1.0',
            "Successful PickCube terminal",
        ]

        for marker in required:
            if marker not in source:
                raise RuntimeError(
                    f"Expected code not found in {script.name}: "
                    f"{marker}"
                )

        print(f"Validated: {script.name}")

    # Check CUDA availability in the active Conda environment.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; "
                "print('CUDA available:', torch.cuda.is_available()); "
                "assert torch.cuda.is_available(), 'CUDA is required'"
            ),
        ],
        cwd=ROOT,
        env=CHILD_ENV,
        check=True,
    )

    print("CUDA pre-flight passed.")


# ============================================================
# COMMON TRAINING ARGUMENTS
# ============================================================

COMMON_ARGS = [
    "--steps", str(STEPS),
    "--seed", str(SEED),
    "--seed-steps", str(SEED_STEPS),

    "--eval-freq", str(EVAL_FREQ),
    "--eval-episodes", str(EVAL_EPISODES),

    "--save-every", str(SAVE_EVERY),

    "--batch-size", str(BATCH_SIZE),
    "--buffer-size", str(BUFFER_SIZE),

    "--iterations", str(ITERATIONS),
    "--num-samples", str(NUM_SAMPLES),
    "--num-elites", str(NUM_ELITES),
    "--num-pi-trajs", str(NUM_PI_TRAJS),
]


# ============================================================
# RUN ONE EXPERIMENT AND DISPLAY LIVE OUTPUT
# ============================================================

def run_experiment(name, script, extra_args, log_path):

    command = [
        sys.executable,
        "-u",
        str(ROOT / script),
    ] + COMMON_ARGS + extra_args

    print("\n")
    print("=" * 75)
    print(f"STARTING EXPERIMENT: {name}")
    print("=" * 75)

    print(f"Training steps: {STEPS:,}")
    print(f"Seed: {SEED}")
    print(f"Random exploration steps: {SEED_STEPS:,}")
    print(f"Evaluation episodes: {EVAL_EPISODES}")
    print(f"Log file: {log_path}")

    print("\nCommand:")
    print(" ".join(command))
    print("\n")

    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", buffering=1) as log_file:

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=CHILD_ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Stream output simultaneously to terminal and log file.
        assert process.stdout is not None

        for line in process.stdout:

            sys.stdout.write(line)
            sys.stdout.flush()

            log_file.write(line)
            log_file.flush()

        return_code = process.wait()

    if return_code != 0:

        print("\n" + "=" * 75)
        print(f"EXPERIMENT FAILED: {name}")
        print("Exit code:", return_code)
        print("Log:", log_path)
        print("=" * 75)

        raise SystemExit(return_code)

    print("\n" + "=" * 75)
    print(f"EXPERIMENT COMPLETED: {name}")
    print("Results:", extra_args[-1])
    print("Log:", log_path)
    print("=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PICKCUBE: 300K FINE-TUNING VS SCRATCH")
    print("=" * 75)

    print("Environment: ManiSkill2 PickCube")
    print("Observation dimension: 39")
    print("Seed:", SEED)
    print("Steps per experiment:", f"{STEPS:,}")
    print("Total training steps:", f"{2 * STEPS:,}")

    validate_setup()

    # Make sure previous outputs are preserved before clearing
    # the working directories.
    archive_previous_results()

    # --------------------------------------------------------
    # EXPERIMENT 1: FINE-TUNING
    # --------------------------------------------------------

    run_experiment(
        name="MT70 PRETRAINED FINE-TUNING",

        script="finetune_pickcube_online.py",

        extra_args=[
            "--checkpoint",
            str(CHECKPOINT),

            "--output-dir",
            str(FINETUNE_DIR.relative_to(ROOT)),
        ],

        log_path=FINETUNE_LOG,
    )

    # --------------------------------------------------------
    # EXPERIMENT 2: TRAIN FROM SCRATCH
    # --------------------------------------------------------

    run_experiment(
        name="TRAINING FROM SCRATCH",

        script="train_pickcube_scratch.py",

        extra_args=[
            "--output-dir",
            str(SCRATCH_DIR.relative_to(ROOT)),
        ],

        log_path=SCRATCH_LOG,
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n")
    print("=" * 75)
    print("BOTH 300K EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nFINE-TUNING RESULTS:")
    print(FINETUNE_DIR)

    print("\nSCRATCH RESULTS:")
    print(SCRATCH_DIR)

    print("\nFINE-TUNING EVALUATION CSV:")
    print(FINETUNE_DIR / "eval.csv")

    print("\nSCRATCH EVALUATION CSV:")
    print(SCRATCH_DIR / "eval.csv")

    print("\nFINE-TUNING LOG:")
    print(FINETUNE_LOG)

    print("\nSCRATCH LOG:")
    print(SCRATCH_LOG)

    print("\nPrevious PickCube results are preserved under archive/.")

    print("\nReady for plotting after both runs finish.")


if __name__ == "__main__":
    main()
