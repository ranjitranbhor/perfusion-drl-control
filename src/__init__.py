"""PerfusionGym - a reinforcement-learning benchmark for continuous mAb perfusion."""
import os as _os, sys as _sys

# The simulator modules import each other flatly (`import perfusion_env`), which
# is how the paper's driver scripts run them. Keep that working when the package
# is installed, so repo scripts and `import perfusiongym` agree.
_here = _os.path.dirname(_os.path.abspath(__file__))
if _here not in _sys.path:
    _sys.path.insert(0, _here)

__version__ = "2.1.0"

from . import perfusion_env                                      # noqa: E402,F401
from .perfusion_env import (                                     # noqa: E402
    PerfusionPlant, FAULTS, sample_scenarios, nominal_params,
)

__all__ = ["PerfusionPlant", "FAULTS", "sample_scenarios", "nominal_params",
           "__version__"]


# Register the benchmark ids on import when gymnasium is installed, so that
# `import perfusiongym; gym.make("PerfusionGym-v0")` works as documented.
# Without gymnasium the simulator still imports and runs on numpy alone.
try:
    from . import perfusion_gym                                  # noqa: F401
    from .perfusion_gym import (                                 # noqa: F401
        PerfusionEnv, PerfusionVectorEnv, register_envs,
        REWARD_PRESETS, EPISODE_METRICS,
    )
    HAS_GYM = True
    __all__ += ["PerfusionEnv", "PerfusionVectorEnv", "register_envs",
                "REWARD_PRESETS", "EPISODE_METRICS"]
except ImportError:                       # gymnasium not installed
    HAS_GYM = False
