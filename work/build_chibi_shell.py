"""Entry point: build clean modular INT2 Q-version (Chibi) mode for Gemini YSM pack."""

from __future__ import annotations

import json

from chibi_builder import MAIN_GEO_P
from chibi_builder.animations import update_animations
from chibi_builder.controller import update_ysm_and_lang, write_chibi_controllers
from chibi_builder.geometry import add_chibi_eye_bones
from chibi_builder.textures import paint_chibi_eye_sprites


def main() -> None:
    main_data = json.loads(MAIN_GEO_P.read_text(encoding="utf-8"))
    uvs = paint_chibi_eye_sprites(main_data)
    add_chibi_eye_bones(main_data, uvs)
    update_animations()
    write_chibi_controllers()
    update_ysm_and_lang()


if __name__ == "__main__":
    main()
