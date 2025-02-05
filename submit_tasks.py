import json
import sys
import subprocess
import itertools
from dataclasses import dataclass

TIME_ESTIMATE_MULTIPLIER = 1.2

@dataclass
class TaskData:
    task_set_name: str
    noise: str
    noise_params: list[float]
    constraints: list[dict]
    n_qubits: int
    t: float
    r: int
    m_aqft: int
    time_per_iteration: int

class TaskExecutor:
    def __init__(self):
        self.tasks = []

    def _create_task(self, task_data):
        noise_params = list(map(str, task_data.noise_params))

        constraints = []
        for constraint in task_data.constraints:
            constraints.append("-constraint")
            ws = list(map(str, constraint["ws"]))
            constraints.append(f"{constraint["a"]},{constraint["b"]},{",".join(ws)}")

        cmd = ["python", "main.py", task_data.noise]
        cmd += constraints
        cmd += ["-noiseParams", ",".join(noise_params)]
        cmd += ["-r", str(task_data.r)]
        cmd += ["-mAQFT", str(task_data.m_aqft)]
        cmd += ["-nQubits", str(task_data.n_qubits)]
        cmd += ["-t", str(task_data.t)]
        cmd += ["--runOriginal", "--runImproved"]
        cmd += ["-output", f"out_{task_data.task_set_name}_{len(self.tasks)}"]

        return cmd

    def __create_tasks(self, task_set_definition):
        task_set_name = task_set_definition["name"]
        time_per_iteration = task_set_definition["time_per_iteration"]
        time_per_iteration = sum(time_per_iteration.values())

        noise = task_set_definition["noise"]
        constraints = task_set_definition["constraints"]
        n_qubits = task_set_definition["n"]
        t = task_set_definition["t"]

        noise_params_list = task_set_definition["noiseParams"]
        rs = task_set_definition["r"]
        m_aqfts = task_set_definition["m_aqft"]

        for noise_params,r,m_aqft in itertools.product(noise_params_list, rs, m_aqfts):
            task_data = TaskData(
                task_set_name=task_set_name,
                noise=noise,
                noise_params=noise_params,
                constraints=constraints,
                n_qubits=n_qubits,
                t=t,
                r=r,
                m_aqft=m_aqft,
                time_per_iteration=time_per_iteration
            )

            task = self._create_task(task_data)
            self.tasks.append(task)

    def submit(self, task_set_definition):
        self.__create_tasks(task_set_definition)
    
    def run(self):
        raise NotImplementedError()
    
class SubprocessTaskExecutor(TaskExecutor):
    def __init__(self):
        super().__init__()

    def run(self):
        processes = []
        for task in self.tasks:
            process = subprocess.Popen(task)
            processes.append(process)
    
        for process in processes:
            process.wait()

class SlurmTaskExecutor(TaskExecutor):
    def __init__(self, grant_name, partition):
        super().__init__()
        self.grant_name = grant_name
        self.partition = partition

    def __estimate_time(self, task_data):
        estimated_time = task_data.time_per_iteration * task_data.r * TIME_ESTIMATE_MULTIPLIER

        hours = int(estimated_time // 3600)
        minutes = int(estimated_time // 60) - (60 * hours)

        return f"{hours}:{minutes:2}:00"

    def _create_task(self, task_data):
        task_cmd = super()._create_task(task_data)

        estimated_time = self.__estimate_time(task_data)

        slurm_cmd = ["sbatch"]
        slurm_cmd += ["-J", f"{task_data.task_set_name}-{len(self.tasks)}"]
        slurm_cmd += ["-N", 1]
        slurm_cmd += ["--ntasks-per-node=1"]
        slurm_cmd += [f"--time={estimated_time}"]
        slurm_cmd += ["-A", self.grant_name]
        slurm_cmd += ["-p", self.partition]
        slurm_cmd += [f"--output=\"output_{task_data.task_set_name}_{len(self.tasks)}.out\""]
        slurm_cmd += [f"--error=\"error_{task_data.task_set_name}_{len(self.tasks)}.err\""]
        
        slurm_cmd += task_cmd

        return slurm_cmd

    def run(self):
        for task in self.tasks:
            subprocess.run(task)

def create_executor(name, params):
    if name == "subprocess":
        return SubprocessTaskExecutor()
    elif name == "slurm":
        return SlurmTaskExecutor(params[0], params[1])
    else:
        return None

if __name__ == "__main__":
    TASK_FILE = sys.argv[1]
    EXECUTOR = sys.argv[2]
    EXECUTOR_PARAMS = sys.argv[3:]

    with open(TASK_FILE, "r") as f:
        data = json.load(f)

    executor = create_executor(EXECUTOR, EXECUTOR_PARAMS)
    for task_set_definition in data["tasks"]:
        executor.submit(task_set_definition)

    executor.run()
