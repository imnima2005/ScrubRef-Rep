from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Set, Tuple

@dataclass
class TrainingContext:
    active_method_name: Optional[str] = None
    active_method_dir: Optional[Path] = None
    active_fit_counter: int = 0

    logged_batch_caps: Set[Tuple[str, Optional[str], int, int, bool]] = field(default_factory=set)