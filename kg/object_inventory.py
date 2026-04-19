import re
from typing import Dict, List


SUPPORTING_HINT_PATTERNS = (
    r"^buffer_",
    r"^handoff_",
    r"^branch\d+$",
    r".*_to_.*",
    r".*_in$",
    r".*_out$",
    r"^gen_to_.*",
    r"^ch\d+$",
    r"^sink$",
)


def _unique_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def extract_object_inventory(model_code: str) -> Dict[str, List[str]]:
    """
    Extract a lightweight inventory of objects from generated simulation code.

    v2 strategy:
    - Equipment:
      detect assignments like:
          machine1 = Machine(env, "Machine1", ...)
          machine2a = Machine(env, "Machine2a", ...)
      and record the display-name string ("Machine1", "Machine2a", ...)
    - Supporting objects:
      detect assignments like:
          branch1 = simpy.Store(...)
          out2a = simpy.Store(...)
      plus common naming hints
    """

    equipment = []
    supporting_objects = []

    lines = model_code.splitlines()

    # 1) Equipment extraction from Machine(...) assignments
    machine_assign_pat = re.compile(
        r'^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*Machine\s*\(\s*env\s*,\s*"([^"]+)"',
        re.IGNORECASE
    )

    for line in lines:
        m = machine_assign_pat.search(line)
        if m:
            equipment.append(m.group(1))

    # 2) Supporting objects from simpy containers/stores
    support_constructor_pat = re.compile(
        r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*simpy\.(Store|FilterStore|Container)\s*\(",
        re.IGNORECASE
    )

    for line in lines:
        m = support_constructor_pat.search(line)
        if m:
            supporting_objects.append(m.group(1))

    # 3) Additional supporting-object hints from variable names
    generic_assign_pat = re.compile(
        r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=",
        re.IGNORECASE
    )

    for line in lines:
        m = generic_assign_pat.search(line)
        if not m:
            continue

        name = m.group(1)

        for hint in SUPPORTING_HINT_PATTERNS:
            if re.match(hint, name, re.IGNORECASE):
                supporting_objects.append(name)
                break

    equipment = _unique_keep_order(equipment)
    supporting_objects = _unique_keep_order(supporting_objects)

    # remove overlap if any
    supporting_objects = [x for x in supporting_objects if x not in equipment]

    return {
        "equipment": equipment,
        "supporting_objects": supporting_objects,
    }