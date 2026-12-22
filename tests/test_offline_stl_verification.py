from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rta.state_data import State, StateData, StateFeed
from rta.dripper import Dripper
from rta.rta import RTA
from rta.config import RTAConfig

def test_dripper():
    """Verify the dripper publishes every state in order and marks the feed complete."""
    robot_states = StateData()

    robot_states.append(State(time=0.0, variables={"dst": 10.0}))
    robot_states.append(State(time=1.0, variables={"dst": 20.0}))
    robot_states.append(State(time=2.0, variables={"dst": 30.0}))

    feed = StateFeed()
    stop_event = threading.Event()

    dripper = Dripper(feed, robot_states, stop_event)
    dripper.start()

    assert len(feed.states) == 3
    assert feed.states[0].variables["dst"] == 10.0
    assert feed.states[1].variables["dst"] == 20.0
    assert feed.states[2].variables["dst"] == 30.0
    assert feed.completed is True
    assert stop_event.is_set() is False

def test_offline_rta(tmp_path):
    """Verify offline RTA consumes the state feed and returns robustness results and failures."""
    config_path = Path(__file__).resolve().with_name("config.json")
    config = RTAConfig.from_json(config_path)
    config.stl_rule_file = str(config_path.parents[1] / config.stl_rule_file)
    config.logging_output_folder = str(tmp_path)

    robot_states = StateData()

    robot_states.append(State(time=0.0, variables={"srf": 1.0, "dnr": 1.0}))
    robot_states.append(State(time=1.0, variables={"srf": 0.5, "dnr": 0.5}))
    robot_states.append(State(time=2.0, variables={"srf": 1.0, "dnr": 1.0}))

    rta = RTA(config, robot_states)
    rta.start_offline()

    assert len(rta.feed.states) == 3
    assert rta.feed.completed is True
    assert len(rta.booter.monitors) > 0

    results = rta.get_robustness_results()
    assert len(results) > 0

    failures = rta.get_failures()
    assert isinstance(failures, list)


if __name__ == "__main__":
    test_dripper()
    tmp_dir = Path(__file__).resolve().parent / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=tmp_dir) as output_dir:
        test_offline_rta(Path(output_dir))
    print("Offline STL verification tests passed.")
