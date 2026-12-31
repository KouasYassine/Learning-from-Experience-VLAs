from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]

LIBERO = ROOT / "external/dsrl_pi0/LIBERO/libero/libero"

task_file = LIBERO / "benchmark/libero_suite_task_map.py"

task_map = runpy.run_path(str(task_file))["libero_task_map"]


for suite, tasks in task_map.items():
    print(f"{suite}: {len(tasks)} tasks")


suite = "libero_90"
task_ids = [33, 56]

for task_id in task_ids:
    task = task_map[suite][task_id]

    print(f"\nTask {task_id}: {task}")

    bddl_path = LIBERO / "bddl_files" / suite / f"{task}.bddl"

    content = bddl_path.read_text(encoding="utf-8")

    goal = content.split("(:goal")[-1]

    print("Goal:", goal)