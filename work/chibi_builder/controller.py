"""Generate YSM 2.6.0 animation controllers and update ysm.json + lang files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from . import CHIBI_COND, CTRL_DIR, CTRL_P, LANG_EN_P, LANG_ZH_P, YSM_P


def write_chibi_controllers() -> None:
    """Write clean YSM 2.6.0 animation controllers:
    - player.post_main: routes idle/walk/run/jump cleanly between normal_* and chibi_*.
    - player.pre_parallel_5: tracks ALL 10 action states (v.g_chibi_state = 0..9) via native ctrl.*,
      and runs chibi_pre_state / chibi_pre_state_extra (unified v.g_fw_base, v.g_h_leg, v.g_h_wid, v.g_chibi_dq).
    - player.pre_parallel_6: drives Q-version > < eyes during sprint & 0.75s elytra firework boost
      via clean chibi_auto_happy_eye (ZERO string-patching of parallel2!).
    """
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    chibi_on = f"({CHIBI_COND})"
    chibi_off = f"(!({CHIBI_COND}))"

    # 1. player.post_main: 9 clean states (passthrough + 4 normal + 4 chibi)
    routed_specs = [
        ("normal_idle", f"!ctrl.playing_extra_animation && ctrl.idle && {chibi_off}"),
        ("normal_walk", f"!ctrl.playing_extra_animation && ctrl.walk && {chibi_off}"),
        ("normal_run",  f"!ctrl.playing_extra_animation && ctrl.run && {chibi_off}"),
        ("normal_jump", f"!ctrl.playing_extra_animation && ctrl.jump && {chibi_off}"),
        ("chibi_idle",  f"!ctrl.playing_extra_animation && ctrl.idle && {chibi_on}"),
        ("chibi_walk",  f"!ctrl.playing_extra_animation && ctrl.walk && {chibi_on}"),
        ("chibi_run",   f"!ctrl.playing_extra_animation && ctrl.run && {chibi_on}"),
        ("chibi_jump",  f"!ctrl.playing_extra_animation && ctrl.jump && {chibi_on}"),
    ]
    passthrough_cond = "ctrl.playing_extra_animation || (!ctrl.idle && !ctrl.walk && !ctrl.run && !ctrl.jump)"

    post_main_states: Dict[str, dict] = {
        "passthrough": {
            "animations": ["chibi_empty"],
            "transitions": [{name: cond} for name, cond in routed_specs],
            "blend_transition": 0.12,
            "blend_via_shortest_path": True,
        }
    }
    for name, _ in routed_specs:
        transitions = [{other: cond} for other, cond in routed_specs if other != name]
        transitions.append({"passthrough": passthrough_cond})
        post_main_states[name] = {
            "animations": [name],
            "transitions": transitions,
            "blend_transition": 0.12,
            "blend_via_shortest_path": True,
        }

    # 2. player.pre_parallel_5: tracks ALL 10 action states for duangduang + computes unified height/speed vars
    mode_specs = [
        ("extra",  6, "ctrl.playing_extra_animation"),
        ("elytra", 5, "!ctrl.playing_extra_animation && ctrl.elytra_fly"),
        ("fly",    4, "!ctrl.playing_extra_animation && ctrl.fly"),
        ("swim",   7, "!ctrl.playing_extra_animation && ctrl.swim"),
        ("ladder", 9, "!ctrl.playing_extra_animation && (ctrl.ladder_up || ctrl.ladder_down)"),
        ("sneak",  8, "!ctrl.playing_extra_animation && (ctrl.sneak || ctrl.sneaking)"),
        ("run",    2, "!ctrl.playing_extra_animation && ctrl.run"),
        ("jump",   3, "!ctrl.playing_extra_animation && ctrl.jump"),
        ("walk",   1, "!ctrl.playing_extra_animation && ctrl.walk"),
        ("other",  0, "!ctrl.playing_extra_animation && !ctrl.elytra_fly && !ctrl.fly && !ctrl.swim && !ctrl.ladder_up && !ctrl.ladder_down && !ctrl.sneak && !ctrl.sneaking && !ctrl.run && !ctrl.jump && !ctrl.walk"),
    ]
    state_tracker: Dict[str, dict] = {}
    for mname, code, _ in mode_specs:
        anim_name = "chibi_pre_state_extra" if mname == "extra" else "chibi_pre_state"
        state_tracker[mname] = {
            "animations": [anim_name],
            "on_entry": [f"v.g_chibi_state={code};"],
            "transitions": [{oname: ocond} for oname, _, ocond in mode_specs if oname != mname],
        }

    # 3. player.pre_parallel_6: Q-version > < eyes (sprint & 0.75s elytra firework boost)
    fw_hold = "(ctrl.hold('mainhand','$minecraft:firework_rocket')||ctrl.hold('offhand','$minecraft:firework_rocket'))"
    fw_use = "(ctrl.use('mainhand','$minecraft:firework_rocket')||ctrl.use('offhand','$minecraft:firework_rocket'))"
    fw_delta = "(ysm.ground_speed2-(v.g_fw_base??ysm.ground_speed2))"
    fw_trigger = (
        f"{chibi_on} && !ctrl.playing_extra_animation && ctrl.elytra_fly && ("
        f"{fw_use} || "
        f"({fw_hold} && {fw_delta}>3.0 && ysm.ground_speed2>12) || "
        f"({fw_delta}>6.5 && q.vertical_speed>-2.0))"
    )
    run_trigger = f"{chibi_on} && !ctrl.playing_extra_animation && ctrl.run"

    eye_controller = {
        "initial_state": "ready",
        "states": {
            "ready": {
                "animations": ["chibi_empty"],
                "on_entry": ["v.g_chibi_fw_eye=0;"],
                "transitions": [
                    {"fw_boost": fw_trigger},
                    {"run_happy": run_trigger},
                ],
            },
            "run_happy": {
                "animations": ["chibi_auto_happy_eye"],
                "on_entry": ["v.g_chibi_fw_eye=0;"],
                "transitions": [
                    {"fw_boost": fw_trigger},
                    {"ready": f"!({run_trigger})"},
                ],
            },
            "fw_boost": {
                "animations": ["chibi_fw_timer", "chibi_auto_happy_eye"],
                "on_entry": ["v.g_chibi_fw_eye=1;"],
                "on_exit": ["v.g_chibi_fw_eye=0;"],
                "transitions": [
                    {"ready": f"q.all_animations_finished || !ctrl.elytra_fly || ctrl.playing_extra_animation || {chibi_off}"},
                ],
            },
        },
    }

    doc = {
        "format_version": "1.19.0",
        "animation_controllers": {
            "player.post_main": {
                "initial_state": "passthrough",
                "states": post_main_states,
            },
            "player.pre_parallel_5": {
                "initial_state": "other",
                "states": state_tracker,
            },
            "player.pre_parallel_6": eye_controller,
        },
    }
    CTRL_P.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote clean YSM 2.6.0 animation controllers -> {CTRL_P.name}")


def update_ysm_and_lang() -> None:
    ysm = json.loads(YSM_P.read_text(encoding="utf-8"))
    player_files = ysm["files"]["player"]
    ctrls = player_files.setdefault("animation_controllers", [])
    if "controller/chibi.animation_controllers.json" not in ctrls:
        ctrls.append("controller/chibi.animation_controllers.json")

    btn = ysm["properties"]["extra_animation_buttons"][0]
    bid = btn["id"]
    forms: List[dict] = btn["config_forms"]
    if any(f.get("value") == "v.roaming.gemini_chibi" for f in forms):
        raise RuntimeError("ysm.json already has gemini_chibi! Reset pack/ysm.json first.")

    forms.insert(
        0,
        {
            "type": "checkbox",
            "title": "INT2",
            "description": "切换到 Q 版",
            "value": "v.roaming.gemini_chibi",
            "default": False,
        },
    )
    for f in forms:
        if f.get("value") == "v.roaming.gemini_chest_delta":
            f["min"] = -1.0
        if f.get("type") == "button" and "一键还原默认" in str(f.get("title", "")):
            if "v.roaming.gemini_chibi=0;" not in f["value"]:
                f["value"] = f["value"].rstrip(";") + ";v.roaming.gemini_chibi=0;"

    YSM_P.write_text(json.dumps(ysm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pat = re.compile(rf"^(properties\.extra_animation_buttons\.{re.escape(bid)}\.config_forms\.)(\d+)(\..+)$")

    def _shift_lang(path: Path, title: str, desc: str) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, str] = {}
        inserted = False
        prefix0 = f"properties.extra_animation_buttons.{bid}.config_forms.0"
        for k, v in data.items():
            m = pat.match(k)
            if m:
                if not inserted:
                    out[f"{prefix0}.title"] = title
                    out[f"{prefix0}.description"] = desc
                    inserted = True
                out[f"{m.group(1)}{int(m.group(2)) + 1}{m.group(3)}"] = v
            else:
                out[k] = v
        if not inserted:
            out[f"{prefix0}.title"] = title
            out[f"{prefix0}.description"] = desc
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    _shift_lang(LANG_ZH_P, "INT2", "切换到 Q 版")
    _shift_lang(LANG_EN_P, "INT2", "Switch to Chibi mode")
    print("Registered animation_controllers + INT2 at config_forms.0 and shifted lang files by +1")
