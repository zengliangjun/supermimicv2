
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking import tracking_env_cfg
from mjlabext.tasks.tracking.mdp import terminations

def make_tracking_env_cfg() -> ManagerBasedRlEnvCfg:
    cfg = tracking_env_cfg.make_tracking_env_cfg()
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=terminations.motion_end, 
        time_out=True, 
        params={"command_name": "motion"}
    )
    return cfg
