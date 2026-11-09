"""Import TrackEverything as a package from third_party/ (the repo dir is the package)."""
import sys

from common import ROOT

_TP = str(ROOT / "third_party")
if _TP not in sys.path:
    sys.path.insert(0, _TP)

from trackeverything.annotation.pi3_long import Pi3LongAnnotator  # noqa: E402
from trackeverything.demo_hf import TrackEverything  # noqa: E402
from trackeverything.third_party.pi3.utils.geometry import recover_intrinsic_from_rays_d  # noqa: E402

__all__ = ["Pi3LongAnnotator", "TrackEverything", "recover_intrinsic_from_rays_d"]
