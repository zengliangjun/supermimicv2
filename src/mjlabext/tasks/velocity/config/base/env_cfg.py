"""Velocity task configuration.

This module provides a factory function to create a base velocity task config.
Robot-specific configurations call the factory and customize as needed.
"""

from dataclasses import replace
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.viewer import ViewerConfig
from . import observation, event, reward, mdps


def make_velocity_env_cfg() -> ManagerBasedRlEnvCfg:
    terrain_scan = RayCastSensorCfg(
        name="terrain_scan",
        frame=ObjRef(type="body", name="", entity="robot"),  # Set per-robot.
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
        max_distance=5.0,
        exclude_parent_body=True,
        debug_vis=True,
        viz=RayCastSensorCfg.VizCfg(show_normals=True),
    )

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(
                terrain_type="generator",
                terrain_generator=replace(ROUGH_TERRAINS_CFG),
                max_init_terrain_level=5,
            ),
            sensors=(terrain_scan,),
            num_envs=1,
            extent=2.0,
        ),
        observations=observation.make_observation(),
        actions=mdps.make_actions(),
        commands=mdps.make_commands(),
        events=event.make_events(),
        rewards=reward.make_rewards(),
        terminations=mdps.make_terminations(),
        curriculum=mdps.make_curriculum(),
        metrics=mdps.make_metrics(),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="",  # Set per-robot.
            distance=3.0,
            elevation=-5.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=35,
            njmax=1500,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=50,  # 10,
                ls_iterations=100,  # 20,
            ),
        ),
        decimation=4,
        episode_length_s=20.0,
    )
