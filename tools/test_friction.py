"""CPU regression for terrain friction. Run with `uv run python tools/test_friction.py`."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.scene import Scene
from mjlab.sim import Simulation

from blinkmimic.dr import DomainRandomizer, XiLayout
from blinkmimic.env import make_scene_cfg, make_sim
from blinkmimic.robot import get_robot


def foot_spec():
    # One free sphere is enough to exercise the same plane contact without G1 assets.
    return mujoco.MjSpec.from_string("""
    <mujoco><worldbody>
      <body name="foot">
        <freejoint/>
        <geom type="sphere" size="0.05"/>
      </body>
    </worldbody></mujoco>
    """)


def startup(friction_range, *, eval_mode=False, spec_fn=None):
    g1 = get_robot("g1")
    robot = replace(
        g1,
        robot_cfg=lambda: EntityCfg(spec_fn=foot_spec),
        joint_names=(),
        com_body="foot",
        dr=replace(g1.dr, friction_range=friction_range),
    )
    scene = Scene(replace(make_scene_cfg(robot, 1), spec_fn=spec_fn), device="cpu")
    sim = Simulation(num_envs=1, cfg=make_sim(robot), model=scene.compile(), device="cpu")
    scene.initialize(mj_model=sim.mj_model, model=sim.model, data=sim.data)
    env = SimpleNamespace(scene=scene, sim=sim, robot=scene["robot"], num_envs=1, device="cpu")
    layout = XiLayout(robot, "cpu")
    xi = torch.zeros(1, layout.dim)
    DomainRandomizer(robot, layout, env, eval_mode=eval_mode).startup(xi)

    # Copy the per-world values back to native MuJoCo to check the combined contact.
    model = sim.mj_model
    model.geom_friction[:] = sim.model.geom_friction[0].numpy()
    return model, layout.get(xi, "friction").item()


class TestGroundFriction(unittest.TestCase):
    def test_contact_matches_context(self):
        # Draw strictly below and above the plane's default friction, regardless of RNG.
        for bounds in ((0.3, 0.5), (1.1, 1.2)):
            with self.subTest(bounds=bounds):
                model, mu = startup(bounds)
                self.assertGreaterEqual(mu, bounds[0] - 1e-6)
                self.assertLessEqual(mu, bounds[1] + 1e-6)
                data = mujoco.MjData(model)
                data.qpos[2] = 0.049  # 1 mm penetration
                mujoco.mj_fwdPosition(model, data)
                self.assertEqual(data.ncon, 1)
                self.assertAlmostEqual(data.contact[0].friction[0], mu, delta=1e-6)
                self.assertAlmostEqual(model.geom("terrain").friction[0], bounds[0], delta=1e-6)

    def test_nominal_friction_with_randomization_disabled(self):
        def set_non_nominal_friction(spec):
            for geom in spec.geoms:
                geom.friction[0] = 0.6

        model, mu = startup((0.3, 1.2), eval_mode=True, spec_fn=set_non_nominal_friction)
        self.assertEqual(mu, 1.0)
        for friction in model.geom_friction[:, 0]:
            self.assertEqual(friction, 1.0)

    def test_unrelated_world_geom_is_unchanged(self):
        def add_obstacle(spec):
            spec.worldbody.add_geom(
                name="obstacle",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[2, 0, 0],
                size=[0.1, 0, 0],
                friction=[0.8, 0.005, 0.0001],
            )

        model, _ = startup((0.3, 1.2), spec_fn=add_obstacle)
        self.assertAlmostEqual(model.geom("obstacle").friction[0], 0.8)
        self.assertAlmostEqual(model.geom("terrain").friction[0], 0.3)


if __name__ == "__main__":
    unittest.main()
