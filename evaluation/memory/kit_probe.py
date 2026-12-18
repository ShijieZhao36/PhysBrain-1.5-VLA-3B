"""Initialize Kit and load the evaluation client before launching any scenes."""
import argparse
from isaaclab.app import AppLauncher
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

parser = argparse.ArgumentParser()
parser.add_argument("--device_id", type=int)
AppLauncher.add_app_launcher_args(parser)
options = parser.parse_args()
add_zero_delay_kit_args(options)
launcher = AppLauncher(options)
try:
    from src.eval_client.eval_env import create_eval_env
    from XPolicyLab.policy.PhysBrainVLA.deploy import eval_one_episode_batch
    print("MEMORY_KIT_READY", flush=True)
finally:
    launcher.app.close()
