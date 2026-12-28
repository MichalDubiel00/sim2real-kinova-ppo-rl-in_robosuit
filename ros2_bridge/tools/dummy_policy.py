"""Private subprocess of dummy_loop. Keep alternate policies out of the GUI worker."""
import os
from pathlib import Path
import re
import sys


def main():
    policy = Path(sys.argv.pop(1)).resolve(strict=True)
    if os.getenv('ROS_LOCALHOST_ONLY') != '1' or os.getenv('RMW_IMPLEMENTATION') != 'rmw_fastrtps_cpp':
        raise ValueError('Local mock DDS required')
    prefix = None
    for topic in ('goto_position', 'joint_states', 'twist_controller/commands',
                  'kinova_color', 'rl_supervisor/cmd', 'rl_supervisor/status'):
        remaps = [arg for arg in sys.argv if arg.startswith('/'+topic+':=')]
        if len(remaps) != 1:
            raise ValueError('Missing unique remap for ' + topic)
        name = remaps[0].split(':=')[1]
        if prefix is None:
            prefix = name.split('/')[1]
        if not re.fullmatch('fixture_[a-f0-9]{12}', prefix) or name != f'/{prefix}/{topic}':
            raise ValueError('Expected isolated mock topic')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import loop_worker
    scenes = loop_worker.bridge.SCENES
    scenes['p85gl'] = dict(scenes['p85gl'], model=str(policy))
    return loop_worker.main()


if __name__ == '__main__':
    sys.exit(main())
