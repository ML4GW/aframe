import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

EPOCH_OFFSET = 315964800
LEAP_SECONDS = 18

DURATION = 7 * 86400
DELAY = 4 * 3600

RUN_DIR = Path(__file__).resolve().parent

AFRAME_REPO = Path.home() / "software/aframe-dev"
CONTAINER_ROOT = Path.home() / "images/aframe"

GPU = "0"

KEYTAB = "/home/aframe.online/robot/aframe-online_robot_aframe.ldas.cit.keytab"
CREDKEY = "aframe-online/robot/aframe.ldas.cit"

PLOTS_DIR = Path.home() / "public_html" / RUN_DIR.name / "sensitivity"

def set_environment():
    os.environ["PATH"] = str(Path(sys.executable).parent) + ":" + os.environ["PATH"]
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    os.environ["AFRAME_CONTAINER_ROOT"] = CONTAINER_ROOT


def authenticate():
    subprocess.run(
        ["kinit", f"{CREDKEY}@LIGO.ORG", "-k", "-t", KEYTAB], check=True
    )
    os.environ["HTTOKENGETOPTS"] = (
        f"-i igwn -r aframe-online --credkey={CREDKEY} --nooidc"
    )


def run_pipeline(start: int, end: int):
    shutil.copy(AFRAME_REPO / "projects" / "online" / "sensitivity.yaml", "config.yaml")
    subprocess.run(["python", AFRAME_REPO / "scripts" / "code_snapshot.py"], check=True)

    command = [
        "snakemake",
        "--snakefile", "code/Snakefile",
        "--configfiles", "code/pipeline/config/config.yaml", "config.yaml",
        "--profile", "code/pipeline/profiles/local",
        "--config",
        f"--test_start={start}",
        f"--test_end={end}",
        f"--pretrained_model_dir={RUN_DIR / 'models'}",
    ]
    with open("snakemake.log", "w") as log:
        subprocess.run(command, stdout=log, stderr=log, check=True)
    

def main():
    set_environment()
    authenticate()

    end = int(time.time() - EPOCH_OFFSET - LEAP_SECONDS - DELAY)
    start = end - DURATION
    week = f"{start}-{end}"

    week_dir = RUN_DIR / "sensitivity" / week
    week_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(week_dir)
    run_pipeline(start, end)

    shutil.copytree("plots", PLOTS_DIR / week, dirs_exist_ok=True)
    

if __name__ == "__main__":
    main()
