import gym
import mani_skill2.envs
import numpy as np
import pprint

def describe(name, value):
    print(f"\n{name}")

    if isinstance(value, dict):
        for key, item in value.items():
            describe(f"{name}.{key}", item)
    else:
        arr = np.asarray(value)
        print("Shape:", arr.shape)
        print("Values:", arr.reshape(-1)[:20])


def inspect_observations():
    print("\n========== STRUCTURED OBSERVATION ==========")

    env = gym.make(
        "PickCube-v0",
        obs_mode="state_dict",
        control_mode="pd_ee_delta_pos",
    )

    try:
        obs = env.reset()
        describe("state_dict", obs)

        base = env.unwrapped

        if hasattr(base.agent, "get_proprioception"):
            describe(
                "agent_proprioception",
                base.agent.get_proprioception()
            )

        if hasattr(base, "_get_obs_extra"):
            describe(
                "environment_extra_observations",
                base._get_obs_extra()
            )

    finally:
        env.close()


def test_aligned_controller():
    print("\n========== TEST PROPOSED CONTROLLER ==========")

    env = gym.make(
        "PickCube-v0",
        obs_mode="state",
        control_mode="pd_ee_delta_pos",
    )

    try:
        base = env.unwrapped
        arm = base.agent.controller.controllers["arm"]

        # Proposed Meta-World-compatible movement semantics.
        arm.config.frame = "base"
        arm.config.lower = -0.01
        arm.config.upper = 0.01

        print("Arm frame:", arm.config.frame)
        print("Arm lower:", arm.config.lower)
        print("Arm upper:", arm.config.upper)

        tests = {
            "positive_world_x": [0.5, 0, 0, 1],
            "positive_world_y": [0, 0.5, 0, 1],
            "positive_world_z": [0, 0, 0.5, 1],
        }

        for name, action in tests.items():

            env.seed(123)
            env.reset()

            before = base.tcp.pose.p.copy()

            for _ in range(3):
                env.step(
                    np.asarray(action, dtype=np.float32)
                )

            after = base.tcp.pose.p.copy()

            print(f"\n{name}")
            print("Before:", before)
            print("After:", after)
            print("World displacement:", after - before)

        print("\n========== GRIPPER SIGN TEST ==========")

        # ManiSkill native -1 means close.
        env.seed(123)
        env.reset()

        before = base.agent.robot.get_qpos()[-2:].copy()

        for _ in range(5):
            env.step(
                np.array([0, 0, 0, -1], dtype=np.float32)
            )

        after = base.agent.robot.get_qpos()[-2:].copy()

        print("Before gripper qpos:", before)
        print("After gripper qpos:", after)
        print("Negative action closes:", np.all(after < before))

    finally:
        env.close()


if __name__ == "__main__":
    inspect_observations()
    test_aligned_controller()
    print("\nAction alignment diagnostic completed.")
