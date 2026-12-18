"""Round-trip synthetic RGB and joint observations through the real WS adapter."""
import sys
import numpy as np
from client_server.ws.model_client import WsModelClient
from XPolicyLab.policy.PhysBrainVLA.deploy import eval_one_episode_batch
from XPolicyLab.utils.process_data import (
    encode_image_bit, get_robot_action_dim_info, pack_robot_state, unpack_robot_state,
)


class Observations:
    """Record two predictions and exercise removal of a finished environment."""
    task_name = "cover_blocks"
    eval_seed = 1
    env_seeds = [0, 1]

    def __init__(self):
        self.dims = get_robot_action_dim_info("arx_x5")
        self.step = 0

    def get_running_env_idx_list(self):
        return [0, 1] if self.step < 3 else [1]

    def is_episode_end(self):
        return self.step >= 32

    def get_obs_batch(self, ids):
        rgb = np.full((480, 640, 3), self.step, np.uint8)
        cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
        vision = {name: {"color": encode_image_bit(rgb)} for name in cameras}
        return [dict(env_idx=i, vision=vision, instruction="Cover the blocks.",
                     state=unpack_robot_state(np.full(14, 0.001*self.step+i*0.01, np.float32),
                                              "joint", self.dims)) for i in ids]

    def take_action_batch(self, actions, ids):
        assert ids == self.get_running_env_idx_list() and len(actions) == len(ids)
        for action in actions:
            v = pack_robot_state({"state": action}, "joint", self.dims)
            assert v.shape == (14,) and np.isfinite(v).all()
        self.step += 1


if __name__ == "__main__":
    client = WsModelClient(url="ws://127.0.0.1:" + sys.argv[1],
                           evaluation_id="probe", trial_id="synthetic",
                           request_timeout_s=600)
    try:
        env = Observations()
        eval_one_episode_batch(env, client)
        assert env.step == 32
        client.call(func_name="reset")
        print("PASS: two synthetic environments, 32 steps, history, joint actions, reset")
    finally:
        client.close()
